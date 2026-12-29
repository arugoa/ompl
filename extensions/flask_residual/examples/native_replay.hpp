// Independent full-state replay for the analytical examples; never called by steering.
#pragma once
#include "flask_residual/connector.hpp"
#include <chrono>
namespace flask_residual::examples {
template<class Model> using Control=Eigen::Matrix<double,Model::Inputs,1>;
template<class Model,class Eta,class Rest> Control<Model> command(const Model& m,const Eta& e,const Eigen::Matrix<double,Model::Outputs,1>& v,const Rest& r) {
  Control<Model> u;if constexpr(Model::Inputs==1)u[0]=m.control(e,v,r);else u=m.control(e,v,r);return u;
}
template<class Model,class X> X physical_rhs(const Model& model,const X& x,const Control<Model>& u) {
  if constexpr(Model::Inputs==1)return model.dynamics(x,u[0]);else return model.dynamics(x,u);
}
template<class Solver> struct Export {
  using Model=std::decay_t<decltype(std::declval<Solver>().model())>;
  using X=Eigen::Matrix<double,Solver::D*Solver::Q+Solver::R,1>;
  std::vector<Control<Model>> actions;
  X initial,goal;
  double dt=0,grid_error=0,seconds=0,max_command=0;
  bool valid=false;
};
template<class Solver> Export<Solver> export_controls(const Solver& solver,const typename Solver::Motion& motion,double native_dt=.001,double grid_tolerance=1e-5) {
  Export<Solver> out;auto begin=std::chrono::steady_clock::now();const auto& model=solver.model();
  int N=std::max(1,int(std::ceil(motion.curve.duration/native_dt)));out.dt=motion.curve.duration/N;
  auto r=solver.rollout(motion.curve,motion.source,2*N);
  out.grid_error=(r.back()-motion.target).norm();
  auto first=motion.curve.evaluate(0),last=motion.curve.evaluate(motion.curve.duration);
  out.initial=model.join(typename Solver::Eta(first.template leftCols<Solver::Q>()),motion.source);
  out.goal=model.join(typename Solver::Eta(last.template leftCols<Solver::Q>()),motion.target);
  bool valid=std::isfinite(out.grid_error)&&out.grid_error<=grid_tolerance;
  out.actions.reserve(N);
  for(int i=0;i<N;i++) {
    auto j=motion.curve.evaluate((i+.5)*out.dt);
    typename Solver::Eta e=j.template leftCols<Solver::Q>();Eigen::Matrix<double,Solver::D,1> v=j.col(Solver::Q);
    auto u=command(model,e,v,r[2*i+1]);
    valid=valid&&u.allFinite()&&model.valid(e,v,r[2*i+1]);out.max_command=std::max(out.max_command,u.cwiseAbs().maxCoeff());out.actions.push_back(u);
  }
  out.valid=valid;out.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();return out;
}
template<class Model,class Exported> auto execute_open_loop(const Model& model,const Exported& sequence,std::vector<typename Exported::X>* states=nullptr) {
  auto x=sequence.initial;
  if(states)states->push_back(x);
  for(const auto& u:sequence.actions)for(int sub=0;sub<4;sub++) {
    double h=sequence.dt/4;
    auto k1=physical_rhs(model,x,u),k2=physical_rhs(model,decltype(x)(x+h*.5*k1),u),k3=physical_rhs(model,decltype(x)(x+h*.5*k2),u),k4=physical_rhs(model,decltype(x)(x+h*k3),u);
    x+=h/6*(k1+2*k2+2*k3+k4);
    if(states)states->push_back(x);
  }
  return x;
}
} // namespace
