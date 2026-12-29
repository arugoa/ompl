// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "connector.hpp"
#include <chrono>

namespace flask_residual {
// Optional OFFLINE analytical actuator-aware planning. This never reads the
// executed state and never installs a feedback/tracking controller.
struct SampledOptions {
  double hold_seconds=.0005, implicit_tolerance=1e-11;
  int implicit_iterations=8, physical_substeps=1;
  size_t max_holds=1000000;
};
template<class Model> struct SampledPlan {
  static constexpr int NX=Model::Outputs*Model::Order+Model::Residuals;
  using X=Eigen::Matrix<double,NX,1>;
  using U=Eigen::Matrix<double,Model::Inputs,1>;
  struct Hold {U command;double seconds;};
  X initial=X::Zero(),terminal=X::Zero();
  std::vector<Hold> holds;
  std::vector<X> states;
  bool valid=false;
  std::string failure;
  double seconds=0;
};
template<class Model,class X,class U> X native_rate(const Model& m,const X& x,const U& u) {
  if constexpr(Model::Inputs==1)return m.dynamics(x,u[0]);else return m.dynamics(x,u);
}
template<class Model,class X,class U> X native_step(const Model& m,const X& x,const U& u,double h) {
  X k1=native_rate(m,x,u),k2=native_rate(m,X(x+h*.5*k1),u),
    k3=native_rate(m,X(x+h*.5*k2),u),k4=native_rate(m,X(x+h*k3),u);
  return X(x+h/6*(k1+2*k2+2*k3+k4));
}
template<class Model,class E,class V,class R> auto native_command(const Model& m,const E& e,const V& v,const R& r) {
  typename SampledPlan<Model>::U u;
  if constexpr(Model::Inputs==1)u[0]=m.control(e,v,r);else u=m.control(e,v,r);
  return u;
}
template<class Model,class Curve>
SampledPlan<Model> decode_sampled(const Model& m,const std::vector<Curve>& curves,
 const typename SampledPlan<Model>::X& initial,SampledOptions opt={},
 const std::function<bool(const typename SampledPlan<Model>::X&)>& state_check={},bool save_states=false) {
  static_assert(Model::Order==2,"This optional sampled decoder currently supports second-order output chains");
  using Result=SampledPlan<Model>;using X=typename Result::X;using U=typename Result::U;
  using Eta=Eigen::Matrix<double,Model::Outputs,2>;using Rest=Eigen::Matrix<double,Model::Residuals,1>;
  Result out;out.initial=out.terminal=initial;auto begin=std::chrono::steady_clock::now();
  auto finish=[&](std::string why){out.failure=why;out.valid=why.empty();out.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();return out;};
  if(!initial.allFinite()||!std::isfinite(opt.hold_seconds)||opt.hold_seconds<=0||
     !std::isfinite(opt.implicit_tolerance)||opt.implicit_tolerance<=0||opt.implicit_iterations<1||
     opt.physical_substeps<1)return finish("invalid_sampled_options");
  X x=initial;Eta e;Rest r;
  auto valid_state=[&](const X& at){if(!at.allFinite())return false;m.encode(at,e,r);return m.state_valid(e,r)&&(!state_check||state_check(at));};
  if(!valid_state(x))return finish("invalid_initial_state");
  if(save_states)out.states.push_back(x);
  try {
    for(const auto& curve:curves) {
      if(!std::isfinite(curve.duration)||curve.duration<=0||!curve.coefficients.allFinite())return finish("invalid_curve");
      double required=std::ceil(curve.duration/opt.hold_seconds);
      if(required>opt.max_holds-out.holds.size()||required>std::numeric_limits<int>::max())return finish("hold_budget");
      int n=std::max(1,int(required));double h=curve.duration/n;
      for(int i=0;i<n;i++) {
        // Exact mean of the polynomial's virtual acceleration on this hold.
        auto left=curve.evaluate(i*h),right=curve.evaluate((i+1)*h);
        Eigen::Matrix<double,Model::Outputs,1> v=(right.col(1)-left.col(1))/h;
        m.encode(x,e,r);U u=native_command(m,e,v,r);bool converged=false;
        for(int iteration=0;iteration<opt.implicit_iterations;iteration++) {
          X middle=native_step(m,x,u,h*.5);m.encode(middle,e,r);
          U candidate=native_command(m,e,v,r);
          if(!candidate.allFinite())return finish("nonfinite_sampled_command");
          double change=(candidate-u).norm();u=candidate;
          if(change<=opt.implicit_tolerance*(1+u.norm())){converged=true;break;}
        }
        if(!converged)return finish("implicit_decode_did_not_converge");
        if(!m.input_valid(u))return finish("native_input_bound");
        out.holds.push_back({u,h});
        for(int sub=0;sub<opt.physical_substeps;sub++) {
          x=native_step(m,x,u,h/opt.physical_substeps);
          if(!valid_state(x))return finish("native_state_constraint");
          if(save_states)out.states.push_back(x);
        }
      }
    }
  } catch(const std::domain_error&){return finish("sampled_chart_singularity");}
  out.terminal=x;return finish("");
}
template<class Model> typename SampledPlan<Model>::X replay_sampled(const Model& m,const SampledPlan<Model>& plan,int substeps=4) {
  if(substeps<1)throw std::invalid_argument("Positive replay substeps required");
  auto x=plan.initial;
  for(const auto& hold:plan.holds)for(int sub=0;sub<substeps;sub++)x=native_step(m,x,hold.command,hold.seconds/substeps);
  return x;
}

struct SampledRefinementOptions {
  SampledOptions decode;
  int updates=8,backtracks=8;
  double residual_tolerance=1e-8,physical_tolerance=1e-3;
  double difference_step=1e-4,rank_relative=1e-12,max_step=100.;
};
template<class Model,int L=(Model::Residuals+Model::Outputs-1)/Model::Outputs+2>
struct SampledRefinement {
  using Solver=Connector<Model,L>;
  std::vector<typename Solver::Curve> curves;
  SampledPlan<Model> plan;
  bool success=false;
  std::string failure;
  double physical_error=std::numeric_limits<double>::infinity(),seconds=0;
  double reference_source_shift=0,reference_terminal_shift=0;
  int updates=0,rollouts=0,rank=0;
};
// Re-shoot OUTPUT parameters on the last edge using the declared held physical
// flow. Reanchor its source to the actual carried output jet; calibrate its
// reference terminal jet and null coefficients against the COMPLETE native goal.
// Reference jets are virtual-input parameters in this mode, not exact physical
// states. There is no additive control repair. The prefix is cached unchanged.
template<class Model,int L=(Model::Residuals+Model::Outputs-1)/Model::Outputs+2>
SampledRefinement<Model,L> refine_sampled(const Model& m,
 const std::vector<typename Connector<Model,L>::Curve>& curves,
 const typename SampledPlan<Model>::X& initial,const typename SampledPlan<Model>::X& goal,
 SampledRefinementOptions opt={},
 const std::function<bool(const typename SampledPlan<Model>::X&)>& state_check={}) {
  using Solver=Connector<Model,L>;using Result=SampledRefinement<Model,L>;using Curve=typename Solver::Curve;
  using Rest=typename Solver::Residual;using Eta=typename Solver::Eta;using Coeff=typename Solver::Coeff;
  static constexpr int NX=SampledPlan<Model>::NX,NE=Solver::D*Solver::Q,NP=Solver::P+NE;
  using Parameters=Eigen::Matrix<double,NP,1>;using Error=typename SampledPlan<Model>::X;
  Result out;out.curves=curves;auto begin=std::chrono::steady_clock::now();
  auto finish=[&](std::string why){out.failure=why;out.success=why.empty();out.plan.valid=why.empty();out.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();return out;};
  if(curves.empty()||!initial.allFinite()||!goal.allFinite()||opt.updates<0||opt.backtracks<1||
     !std::isfinite(opt.residual_tolerance)||opt.residual_tolerance<=0||
     !std::isfinite(opt.physical_tolerance)||opt.physical_tolerance<=0||
     !std::isfinite(opt.difference_step)||opt.difference_step<=0||
     !std::isfinite(opt.max_step)||opt.max_step<=0||
     !std::isfinite(opt.rank_relative)||opt.rank_relative<=0||opt.rank_relative>=1)return finish("invalid_refinement_query");
  Eta goal_eta;Rest goal_rest;m.encode(goal,goal_eta,goal_rest);
  if(!m.state_valid(goal_eta,goal_rest)||(state_check&&!state_check(goal)))return finish("invalid_native_goal");
  std::vector<Curve> prefix(curves.begin(),curves.end()-1);
  // Query-domain/geometry constraints are enforced on the final whole path.
  // Trial endpoint maps may cross those constraints, but never bypass the
  // model's finite/chart/input checks and are never exported as valid plans.
  auto head=decode_sampled(m,prefix,initial,opt.decode);out.rollouts++;
  if(!head.valid)return finish(head.failure);
  Options basis_options;basis_options.steps=1;
  Solver basis(m,curves.back().duration,basis_options);Parameters c=Parameters::Zero();
  Eta actual_source;Rest actual_rest;m.encode(head.terminal,actual_source,actual_rest);
  Eta reference_source=curves.back().evaluate(0).template leftCols<Solver::Q>();
  Eta reference_goal=curves.back().evaluate(curves.back().duration).template leftCols<Solver::Q>();
  out.reference_source_shift=(actual_source-reference_source).norm();
  auto candidate_curve=[&](const Parameters& at){
    Eta end_delta=goal_eta-reference_goal;for(int d=0;d<Solver::D;d++)for(int q=0;q<Solver::Q;q++)end_delta(d,q)+=at[Solver::P+d*Solver::Q+q];
    Curve curve=curves.back();curve.coefficients+=basis.curve(Eta(actual_source-reference_source),end_delta,Coeff(at.template head<Solver::P>())).coefficients;return curve;
  };
  auto evaluate=[&](const Parameters& at){out.rollouts++;return decode_sampled(m,std::vector<Curve>{candidate_curve(at)},head.terminal,opt.decode);};
  auto tail=evaluate(c);if(!tail.valid)return finish(tail.failure);
  auto error=[&](const auto& plan){return Error(plan.terminal-goal);};
  Error e=error(tail);
  for(int iteration=0;e.template lpNorm<Eigen::Infinity>()>opt.residual_tolerance;iteration++) {
    if(iteration>=opt.updates)return finish("sampled_correction_budget");
    Eigen::Matrix<double,NX,NP> J;
    for(int j=0;j<NP;j++) {
      double h=opt.difference_step*(1+std::abs(c[j]));Parameters plus=c,minus=c;plus[j]+=h;minus[j]-=h;
      auto a=evaluate(plus),b=evaluate(minus);
      if(!a.valid||!b.valid)return finish("sampled_sensitivity_domain");
      J.col(j)=(error(a)-error(b))/(2*h);
    }
    if(!J.allFinite())return finish("nonfinite_sampled_sensitivity");
    Eigen::JacobiSVD<Eigen::Matrix<double,NX,NP>> svd(J,Eigen::ComputeFullU|Eigen::ComputeFullV);
    svd.setThreshold(opt.rank_relative);out.rank=svd.rank();
    if(!out.rank)return finish("sampled_rank_deficient");
    Parameters delta=svd.solve(-e);if(!delta.allFinite())return finish("sampled_invalid_step");
    if(out.rank<NX&&(J*delta+e).squaredNorm()>=e.squaredNorm()*(1-1e-12))return finish("sampled_rank_deficient");
    if(delta.norm()>opt.max_step)delta*=opt.max_step/delta.norm();
    bool improved=false;
    for(int line=0;line<opt.backtracks;line++) {
      Parameters next=c+std::ldexp(1.,-line)*delta;auto trial=evaluate(next);
      if(!trial.valid)continue;Error next_error=error(trial);
      if(next_error.allFinite()&&next_error.squaredNorm()<e.squaredNorm()) {c=next;e=next_error;tail=std::move(trial);improved=true;break;}
    }
    out.updates=iteration+1;if(!improved)return finish("sampled_no_descent");
  }
  out.curves.back()=candidate_curve(c);out.plan=std::move(head);
  out.reference_terminal_shift=(out.curves.back().evaluate(curves.back().duration).template leftCols<Solver::Q>()-goal_eta).norm();
  out.plan.holds.insert(out.plan.holds.end(),tail.holds.begin(),tail.holds.end());
  out.plan.terminal=tail.terminal;
  // Independently replay the SAME commands on a four-times-finer native grid;
  // fail closed on any input, chart, state/domain, or final physical violation.
  auto x=initial;Eta check_eta;Rest check_rest;
  for(const auto& hold:out.plan.holds) {
    if(!m.input_valid(hold.command))return finish("verified_native_input_bound");
    for(int sub=0;sub<4;sub++) {
      x=native_step(m,x,hold.command,hold.seconds/4);m.encode(x,check_eta,check_rest);
      if(!x.allFinite()||!m.state_valid(check_eta,check_rest)||(state_check&&!state_check(x)))return finish("verified_native_state_constraint");
    }
  }
  out.physical_error=(x-goal).norm();
  if(!std::isfinite(out.physical_error)||out.physical_error>opt.physical_tolerance)return finish("verified_native_goal_mismatch");
  return finish("");
}
} // namespace flask_residual
