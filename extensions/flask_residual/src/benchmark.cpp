#include "flask_residual/connector.hpp"
#include "models.hpp"
#include "native_replay.hpp"
#include "flask_residual/sampled_decode.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <memory>
using namespace flask_residual;using namespace flask_residual::examples;
using Clock=std::chrono::steady_clock;
double micros(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}
template<class X>void array(std::ostream& out,const X& x){out<<"[";for(int i=0;i<x.size();i++){if(i)out<<",";out<<x.data()[i];}out<<"]";}
template<class Model> void cases(Model model,std::string label,int count,std::ostream& out,std::ostream* traces,bool multi,bool sampled,unsigned seed) {
  Options options;options.integration=Integration::AnalyticalRK4;options.verify_grid=true;options.steps=64;options.updates=6;options.endpoint_tolerance=1e-9;
  double T=.6;
  auto setup=Clock::now();Connector<Model> solver(model,T,options);double setup_us=micros(setup,Clock::now());
  std::vector<std::unique_ptr<Connector<Model>>> alternatives;
  if(multi)for(int factor:{2,4}){auto next=options;next.steps*=factor;next.updates=16;alternatives.push_back(std::make_unique<Connector<Model>>(model,T*factor,next));}
  double total_setup_us=micros(setup,Clock::now());
  auto generator_options=options;generator_options.basis=Basis::BoundaryBumps;generator_options.minimum_effort=false;Connector<Model> generator(model,T,generator_options);
  std::mt19937 rng(seed);std::normal_distribution<double> normal(0,1);
  for(std::string cohort:{"attainable_local","independent_local"})for(int id=0;id<count;id++) {
    typename Connector<Model>::Eta a,b;typename Connector<Model>::Residual ra,rb;
    for(int i=0;i<a.size();i++){a.data()[i]=.025*normal(rng);b.data()[i]=.025*normal(rng);}
    for(int i=0;i<ra.size();i++){ra[i]=.015*normal(rng);rb[i]=.015*normal(rng);}
    if(cohort=="attainable_local") {
      typename Connector<Model>::Coeff known;for(int j=0;j<known.size();j++)known[j]=.2*normal(rng);
      auto curve=generator.curve(a,b,known);rb=generator.rollout(curve,ra,512).back();
    }
    auto t0=Clock::now();auto m=solver.connect(a,ra,b,rb);Connector<Model>* selected=&solver;int duration_attempts=1;
    if(multi&&!m.success())for(auto& alternative:alternatives){m=alternative->connect(a,ra,b,rb);selected=alternative.get();duration_attempts++;if(m.success())break;}
    double connect_us=micros(t0,Clock::now());
    bool verified=false;double grid=-1,export_us=0,error=-1,maxu=0;int holds=0;
    bool sampled_ok=false;double sampled_error=-1,sampled_us=0,sampled_source_shift=0,sampled_terminal_shift=0;int sampled_updates=0;std::string sampled_failure;
    if(m.success()) {
      auto commands=export_controls(*selected,m,.0005,2e-5);verified=commands.valid;grid=commands.grid_error;export_us=commands.seconds*1e6;maxu=commands.max_command;holds=commands.actions.size();
      if(verified) {
        auto final=execute_open_loop(model,commands);error=(final-commands.goal).norm();
        if(traces&&id<2&&!sampled) {
          auto& stream=*traces;stream<<std::setprecision(17)<<"{\"model\":\""<<label<<"\",\"cohort\":\""<<cohort<<"\",\"case\":"<<id<<",\"dt\":"<<commands.dt<<",\"initial\":";array(stream,commands.initial);
          stream<<",\"goal\":";array(stream,commands.goal);stream<<",\"final\":";array(stream,final);stream<<",\"commands\":[";
          for(size_t j=0;j<commands.actions.size();j++){if(j)stream<<",";array(stream,commands.actions[j]);}stream<<"]}\n";
        }
      }
    }
    if(sampled&&m.success()) {
      auto initial=model.join(a,ra),goal=model.join(b,rb);auto result=refine_sampled(model,std::vector<typename Connector<Model>::Curve>{m.curve},initial,goal);
      sampled_ok=result.success;sampled_error=std::isfinite(result.physical_error)?result.physical_error:-1;sampled_us=result.seconds*1e6;sampled_updates=result.updates;sampled_failure=result.failure;sampled_source_shift=result.reference_source_shift;sampled_terminal_shift=result.reference_terminal_shift;
      if(traces&&id<2&&result.success) {
        auto final=replay_sampled(model,result.plan);auto& stream=*traces;stream<<std::setprecision(17)<<"{\"model\":\""<<label<<"\",\"cohort\":\""<<cohort<<"\",\"case\":"<<id<<",\"dt\":"<<result.plan.holds.front().seconds<<",\"initial\":";array(stream,initial);stream<<",\"goal\":";array(stream,goal);stream<<",\"final\":";array(stream,final);stream<<",\"commands\":[";for(size_t j=0;j<result.plan.holds.size();j++){if(j)stream<<",";array(stream,result.plan.holds[j].command);}stream<<"]}\n";
      }
    }
    out<<std::setprecision(16)<<"{\"model\":\""<<label<<"\",\"cohort\":\""<<cohort<<"\",\"case\":"<<id
      <<",\"status\":\""<<name(m.status)<<"\",\"model_plan\":"<<(m.success()?"true":"false")<<",\"verified_plan\":"<<(verified?"true":"false")
      <<",\"seed\":"<<seed<<",\"minimum_effort\":"<<(selected->options().minimum_effort?"true":"false")<<",\"sampled_mode\":"<<(sampled?"true":"false")<<",\"sampled_success\":"<<(sampled_ok?"true":"false")<<",\"sampled_error\":"<<sampled_error<<",\"sampled_refinement_us\":"<<sampled_us<<",\"sampled_reference_source_shift\":"<<sampled_source_shift<<",\"sampled_reference_terminal_shift\":"<<sampled_terminal_shift<<",\"sampled_updates\":"<<sampled_updates<<",\"sampled_failure\":\""<<sampled_failure<<"\",\"connector_us\":"<<connect_us<<",\"export_verify_us\":"<<export_us<<",\"verified_planning_us\":"<<connect_us+export_us<<",\"connector_initialization_us\":"<<setup_us<<",\"all_cache_initialization_us\":"<<total_setup_us
      <<",\"endpoint_error\":"<<(std::isfinite(m.endpoint_error)?m.endpoint_error:-1)<<",\"grid_error\":"<<grid<<",\"physical_error\":"<<error<<",\"max_native_command\":"<<maxu
      <<",\"holds\":"<<holds<<",\"native_hold_seconds\":0.0005,\"solver_phases\":"<<m.solver_phases<<",\"updates\":"<<m.updates<<",\"update_budget\":"<<selected->options().updates<<",\"rollouts\":"<<m.rollouts<<",\"steps\":"<<selected->options().steps<<",\"duration\":"<<selected->duration()<<",\"duration_attempts\":"<<duration_attempts
      <<",\"integration\":\"analytical_RK4\",\"execution\":\"planned midpoint command holds; no feedback or clipping\",\"eta_column_major\":true,\"eta_start\":";
    array(out,a);out<<",\"eta_goal\":";array(out,b);out<<",\"residual_start\":";array(out,ra);out<<",\"residual_goal\":";array(out,rb);out<<"}\n";
  }
}
int main(int argc,char**argv) {
  int count=argc>1?std::stoi(argv[1]):100;
  bool multi=argc>3&&std::string(argv[3])=="multi";
  bool sampled=argc>4&&std::string(argv[4])=="sampled";
  unsigned seed=argc>5?std::stoul(argv[5]):20261228;
  std::ofstream tracefile;if(argc>2)tracefile.open(argv[2]);std::ostream* traces=tracefile.is_open()?&tracefile:nullptr;
  Mechanical2 m;
  for(auto plant:{Mechanical2::Plant::RepoCart,Mechanical2::Plant::RepoAcrobot,Mechanical2::Plant::DFKIPendubot,Mechanical2::Plant::DFKIAcrobot})for(bool noncollocated:{false,true}) {
    m.plant=plant;m.noncollocated=noncollocated;
    std::string label=plant==Mechanical2::Plant::RepoCart?"repo_cart":(plant==Mechanical2::Plant::RepoAcrobot?"repo_acrobot":(plant==Mechanical2::Plant::DFKIPendubot?"dfki_pendubot":"dfki_acrobot"));
    label+=noncollocated?"_noncollocated":"_collocated";cases(m,label,count,std::cout,traces,multi,sampled,seed);
  }
  cases(TowedMass{},"repo_towed_mass",count,std::cout,traces,multi,sampled,seed);
  cases(PlanarQuad{},"mit_planar_quad_partial",count,std::cout,traces,multi,sampled,seed);
}
