#pragma once
#include "native_held.hpp"
#include <map>
#include <memory>
namespace flask_planning {
// Analytical-only graph contract. A continuous FLASK connection is a proposal;
// the edge is admitted only if unchanged native-period commands realize the
// COMPLETE physical endpoint in the declared analytical native flow.
template<class AnalyticalModel> struct NativeGraph:AnalyticalModel {
 static constexpr bool NativeGraphContract=true;
 using Plan=flask_planning_native::SampledPlan<AnalyticalModel>;
 using X=typename Plan::X;
 struct Cache {
  std::map<std::vector<double>,Plan> edges;Plan final_plan;
  std::size_t candidate_rejections=0,candidate_checks=0,cache_hits=0;
  double local_refinement_seconds=0.;int one_sided_columns=0,sensitivity_backtracks=0;
 };
 std::shared_ptr<Cache> native=std::make_shared<Cache>();
 double control_dt=.05,physical_tolerance=1e-3;
 void reset_native_cache(){native=std::make_shared<Cache>();}
 template<class Motion> std::vector<double> key(const Motion& m)const{
  std::vector<double> k{m.curve.duration};k.insert(k.end(),m.curve.coefficients.data(),m.curve.coefficients.data()+m.curve.coefficients.size());
  k.insert(k.end(),m.source.data(),m.source.data()+m.source.size());k.insert(k.end(),m.target.data(),m.target.data()+m.target.size());return k;
 }
 template<class Motion> auto refine(const Motion& motion,const X& initial)const{
  using Curve=std::decay_t<decltype(motion.curve)>;using E=Eigen::Matrix<double,AnalyticalModel::Outputs,AnalyticalModel::Order>;
  X target=this->join(E(motion.curve.evaluate(motion.curve.duration).template leftCols<AnalyticalModel::Order>()),motion.target);
  flask_planning_native::SampledRefinementOptions options;options.decode.hold_seconds=control_dt;options.updates=32;options.physical_tolerance=physical_tolerance;
  constexpr int L=Curve::Degree-2*AnalyticalModel::Order+1;
  auto result=flask_planning_native::refine_sampled<AnalyticalModel,L>(static_cast<const AnalyticalModel&>(*this),std::vector<Curve>{motion.curve},initial,target,options);
  native->local_refinement_seconds+=result.seconds;native->one_sided_columns+=result.one_sided_columns;native->sensitivity_backtracks+=result.sensitivity_backtracks;return result;
 }
 template<class Motion> bool native_connection_valid(const Motion& motion)const{
  auto identity=key(motion);auto found=native->edges.find(identity);if(found!=native->edges.end()){native->cache_hits++;return found->second.valid;}
  native->candidate_checks++;using E=Eigen::Matrix<double,AnalyticalModel::Outputs,AnalyticalModel::Order>;
  X initial=this->join(E(motion.curve.evaluate(0).template leftCols<AnalyticalModel::Order>()),motion.source);auto result=refine(motion,initial);
  if(!result.success)native->candidate_rejections++;
  native->edges.emplace(std::move(identity),result.plan);return result.success;
 }
 template<class Motion,class Eta,class Rest> bool native_path(const std::vector<Motion>& motions,const Eta& a,const Rest& ra,const Eta& b,const Rest& rb)const{
  Plan whole;whole.initial=this->join(a,ra);X carried=whole.initial,goal=this->join(b,rb);
  for(const auto& motion:motions){
   auto found=native->edges.find(key(motion));Plan edge;
   if(found!=native->edges.end()&&found->second.valid&&(found->second.initial-carried).norm()==0.)edge=found->second;
   else {auto refined=refine(motion,carried);if(!refined.success)return false;edge=std::move(refined.plan);}
   for(const auto& hold:edge.holds){
    if(!this->input_valid(hold.command))return false;bool valid=true;
    auto check=[&](const X& x){Eta e;Rest r;this->encode(x,e,r);if(!x.allFinite()||!this->state_valid(e,r))valid=false;};
    if constexpr(AnalyticalModel::Inputs==1)carried=this->physical_step_checked(carried,hold.command[0],hold.seconds,check);
    else carried=this->physical_step_checked(carried,hold.command,hold.seconds,check);
    if(!valid)return false;whole.holds.push_back(hold);
   }
  }
  whole.terminal=carried;whole.valid=(carried-goal).norm()<=physical_tolerance;
  if(!whole.valid)return false;native->final_plan=std::move(whole);return true;
 }
};
}
