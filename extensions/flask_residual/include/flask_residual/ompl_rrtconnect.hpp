// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "connector.hpp"
#include <ompl/base/SpaceInformation.h>
#include <ompl/base/ScopedState.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>
#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <random>

namespace flask_residual {
// Explicit full-edge adapter: one unmodified OMPL RRTConnect. No straight-line
// residual motion, no intermediate insertion, no backward residual inverse.
template<class Model,int L=(Model::Residuals+Model::Outputs-1)/Model::Outputs+2,class Steering=Connector<Model,L>>
class RRTConnect {
 public:
  using Solver=Steering;using Motion=typename Solver::Motion;
  using Eta=typename Solver::Eta;using Rest=typename Solver::Residual;
  static constexpr int NE=Solver::D*Solver::Q,NR=Solver::R,NZ=NE+NR;
  using State=Eigen::Matrix<double,NZ,1>;
  struct Result {
    bool success=false;std::string failure;
    std::vector<Motion> motions;
    double setup_seconds=0,search_seconds=0,refinement_seconds=0,export_seconds=0,planning_wall_seconds=0;
    int refinement_levels=0;
    size_t attempted=0,accepted=0,cached=0;
  };
  RRTConnect(Model model,std::vector<double> durations,Options opt={}):model_(model),options_(opt) {
    if(durations.empty())throw std::invalid_argument("At least one duration required");
    for(double T:durations)solvers_.push_back(std::make_unique<Solver>(model,T,opt));
  }
  static State pack(const Eta& e,const Rest& r) {State z;for(int d=0;d<Solver::D;d++)for(int q=0;q<Solver::Q;q++)z[d*Solver::Q+q]=e(d,q);if constexpr(NR)z.template tail<NR>()=r;return z;}
  static void unpack(const State& z,Eta& e,Rest& r) {for(int d=0;d<Solver::D;d++)for(int q=0;q<Solver::Q;q++)e(d,q)=z[d*Solver::Q+q];if constexpr(NR)r=z.template tail<NR>();}
  Result plan(const State& start,const State& goal,const State& low,const State& high,double seconds=1.,unsigned seed=0) {
    namespace ob=ompl::base;namespace og=ompl::geometric;
    Result result;auto begin=Clock::now();cache_.clear();active_=&result;
    if(!start.allFinite()||!goal.allFinite()||!low.allFinite()||!high.allFinite()||
       (high.array()<=low.array()).any()||(start.array()<low.array()).any()||(start.array()>high.array()).any()||
       (goal.array()<low.array()).any()||(goal.array()>high.array()).any()||!std::isfinite(seconds)||seconds<=0) {result.failure="invalid_query";active_=nullptr;return result;}
    lower_=low;upper_=high;
    auto space=std::make_shared<FullEdgeSpace>(NZ);
    ob::RealVectorBounds bounds(NZ);for(int i=0;i<NZ;i++){bounds.setLow(i,low[i]);bounds.setHigh(i,high[i]);}space->setBounds(bounds);
    space->setStateSamplerAllocator([goal,seed](const ob::StateSpace* owner){return std::make_shared<Sampler>(owner,goal,seed);});
    og::SimpleSetup setup(space);auto si=setup.getSpaceInformation();
    setup.setStateValidityChecker([this,space](const ob::State* s){Eta e;Rest r;auto z=read(s);unpack(z,e,r);return space->satisfiesBounds(s)&&z.allFinite()&&model_.state_valid(e,r);});
    auto validator=std::make_shared<Validator>(si,*this);si->setMotionValidator(validator);
    ob::ScopedState<> a(space),b(space);write(start,a.get());write(goal,b.get());setup.setStartAndGoalStates(a,b);
    auto planner=std::make_shared<og::RRTConnect>(si,false);planner->setRange(std::numeric_limits<double>::infinity());setup.setPlanner(planner);setup.setup();
    auto search=Clock::now();result.setup_seconds=elapsed(begin,search);
    auto status=setup.solve(seconds);auto exported=Clock::now();result.search_seconds=elapsed(search,exported);
    if(status!=ob::PlannerStatus::EXACT_SOLUTION) {result.failure="no_exact_plan_within_budget";result.planning_wall_seconds=elapsed(begin,Clock::now());active_=nullptr;return result;}
    auto& path=setup.getSolutionPath();std::vector<Motion> seeds;
    for(size_t i=1;i<path.getStateCount();i++) {
      auto x=read(path.getState(i-1)),y=read(path.getState(i));if((x-y).norm()==0)continue;
      auto found=find(x,y);if(!found){result.failure="missing_cached_edge";break;}
      seeds.push_back(*found);
    }
    Eta eg;Rest rg;unpack(goal,eg,rg);
    auto refinement_begin=Clock::now();
    int max_level=(options_.verify_grid&&options_.integration==Integration::AnalyticalRK4)?options_.global_refinements:0;
    for(int level=0;result.failure.empty()&&level<=max_level;level++) {
      result.refinement_levels=level;result.motions.clear();Rest carried;Eta current;unpack(start,current,carried);
      for(const auto& original:seeds) {
        Options refined=options_;refined.steps*=1<<level;
        if(refined.steps>1000000){result.failure="refinement_grid_limit";break;}
        std::unique_ptr<Solver> temporary;Solver* solver=nullptr;
        if(!level)for(auto& item:solvers_)if(item->duration()==original.curve.duration)solver=item.get();
        if(!solver){temporary=std::make_unique<Solver>(model_,original.curve.duration,refined);solver=temporary.get();}
        Eta destination=original.curve.evaluate(original.curve.duration).template leftCols<Solver::Q>();
        // Reconnect from the ACTUAL carried residual. Old coefficients are only
        // a warm start, never a permission to reset at an approximate node.
        Eta old_source=original.curve.evaluate(0).template leftCols<Solver::Q>();
        bool identical_source=(current-old_source).norm()==0&&(carried-original.source).norm()==0;
        Motion motion=(!level&&identical_source)?original:
          solver->connect(current,carried,destination,original.target,original.correction);
        if(!motion.success()||!within_bounds(motion)){result.failure="global_reconnection_rejected";break;}
        carried=motion.residual.back();current=motion.curve.evaluate(motion.curve.duration).template leftCols<Solver::Q>();result.motions.push_back(std::move(motion));
      }
      if(result.failure.empty()&&((current-eg).norm()>1e-8||(carried-rg).norm()>options_.endpoint_tolerance))result.failure="global_endpoint";
      if(result.failure.empty()&&options_.verify_grid) {
        Rest fine;Eta ignored;unpack(start,ignored,fine);
        for(const auto& motion:result.motions) {
          Solver* solver=nullptr;for(auto& item:solvers_)if(item->duration()==motion.curve.duration)solver=item.get();
          std::vector<Rest> samples;
          try {samples=solver->rollout(motion.curve,fine,2*int(motion.residual.size()-1));}
          catch(const std::domain_error&){result.failure="invalid_global_fine_rollout";break;}
          fine=samples.back();
          if(!solver->valid_trajectory(motion.curve,samples)||!within_bounds(motion.curve,samples))result.failure="invalid_global_fine_trajectory";
          if(!result.failure.empty())break;
        }
        if(result.failure.empty()&&(fine-rg).norm()>options_.grid_tolerance)result.failure="global_integration_grid_mismatch";
      }
      if(result.failure.empty())break;
      if(level<max_level) {
        if(result.motions.size()==seeds.size())seeds=result.motions;
        result.failure.clear();
      }
    }
    result.refinement_seconds=elapsed(refinement_begin,Clock::now());
    result.success=result.failure.empty();result.export_seconds=std::max(0.,elapsed(exported,Clock::now())-result.refinement_seconds);result.planning_wall_seconds=elapsed(begin,Clock::now());active_=nullptr;return result;
  }
 private:
  using Clock=std::chrono::steady_clock;
  static double elapsed(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double>(b-a).count();}
  struct Key {std::array<double,2*NZ> values;bool operator<(const Key& o)const{return values<o.values;}};
  Model model_;Options options_;State lower_,upper_;std::vector<std::unique_ptr<Solver>>solvers_;std::map<Key,std::shared_ptr<const Motion>>cache_;Result* active_=nullptr;
  bool within_bounds(const typename Solver::Curve& curve,const std::vector<Rest>& rows)const {
    for(size_t i=0;i<rows.size();i++) {
      auto j=curve.evaluate(curve.duration*i/(rows.size()-1));
      State z=pack(Eta(j.template leftCols<Solver::Q>()),rows[i]);
      if(!z.allFinite()||(z.array()<lower_.array()-1e-10).any()||(z.array()>upper_.array()+1e-10).any())return false;
    }
    return true;
  }
  bool within_bounds(const Motion& m)const{return within_bounds(m.curve,m.residual);}
  static State read(const ompl::base::State* s){State z;auto p=s->as<ompl::base::RealVectorStateSpace::StateType>()->values;for(int i=0;i<NZ;i++)z[i]=p[i];return z;}
  static void write(const State& z,ompl::base::State* s){auto p=s->as<ompl::base::RealVectorStateSpace::StateType>()->values;for(int i=0;i<NZ;i++)p[i]=z[i];}
  std::shared_ptr<const Motion> find(const State& a,const State& b) {
    Key key;for(int i=0;i<NZ;i++){key.values[i]=a[i];key.values[NZ+i]=b[i];}
    auto cached=cache_.find(key);if(cached!=cache_.end()){if(active_)active_->cached++;return cached->second;}
    Eta ea,eb;Rest ra,rb;unpack(a,ea,ra);unpack(b,eb,rb);
    for(auto& solver:solvers_) {if(active_)active_->attempted++;auto motion=solver->connect(ea,ra,eb,rb);
      if(motion.success()&&within_bounds(motion)){if(active_)active_->accepted++;auto ptr=std::make_shared<Motion>(std::move(motion));cache_[key]=ptr;return ptr;}}
    cache_[key]=nullptr;return nullptr;
  }
  class FullEdgeSpace:public ompl::base::RealVectorStateSpace {
   public:explicit FullEdgeSpace(unsigned n):RealVectorStateSpace(n){}
    double stepFraction(const ompl::base::State*,const ompl::base::State*,double)const override{return 1.;}
    bool hasSymmetricInterpolate()const override{return false;}
    void interpolate(const ompl::base::State* a,const ompl::base::State* b,double t,ompl::base::State* out)const override {
      if(t==0)copyState(out,a);else if(t==1)copyState(out,b);
      else throw std::logic_error("Full-edge residual adapter does not support intermediate interpolation");
    }
  };
  class Sampler:public ompl::base::RealVectorStateSampler {
    State goal_;std::mt19937 random_;bool first_=true;
   public:Sampler(const ompl::base::StateSpace* s,State goal,unsigned seed):RealVectorStateSampler(s),goal_(goal),random_(seed){}
    void sampleUniform(ompl::base::State* s)override {
      if(first_){first_=false;write(goal_,s);return;}
      const auto& bounds=static_cast<const ompl::base::RealVectorStateSpace*>(space_)->getBounds();
      State z;for(int i=0;i<NZ;i++)z[i]=std::uniform_real_distribution<double>(bounds.low[i],bounds.high[i])(random_);write(z,s);
    }
  };
  class Validator:public ompl::base::MotionValidator {
    RRTConnect& owner_;
   public:Validator(const ompl::base::SpaceInformationPtr& si,RRTConnect& owner):MotionValidator(si),owner_(owner){}
    bool checkMotion(const ompl::base::State* a,const ompl::base::State* b)const override {
      auto x=read(a),y=read(b);if((x-y).norm()==0){valid_++;return true;}
      bool ok=bool(owner_.find(x,y));if(ok)valid_++;else invalid_++;return ok;
    }
    bool checkMotion(const ompl::base::State* a,const ompl::base::State* b,std::pair<ompl::base::State*,double>& last)const override {
      bool ok=checkMotion(a,b);
      if(!ok){last.second=0.;if(last.first)si_->copyState(last.first,a);}return ok;
    }
  };
};
} // namespace
