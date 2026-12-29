#pragma once
#include "flask_residual/connector.hpp"
#include <memory>
namespace flask_planning {
// Optional external adapter: rejected coarse-grid roots get bounded 2x retries.
// Successful base calls take the original path. All tolerances, constraints,
// native command maps, and output endpoint jets remain unchanged.
template<class Model,int L=(Model::Residuals+Model::Outputs-1)/Model::Outputs+2>
class GridRefinedSteering:public flask_residual::Connector<Model,L> {
 using Base=flask_residual::Connector<Model,L>;
 public:
 using Curve=typename Base::Curve;
 private:
 static constexpr int NC=Base::D*(Curve::Degree+1);
 Eigen::Matrix<double,NC,Base::P> basis_;
 std::vector<std::unique_ptr<Base>> finer_;
 public:
 using typename Base::Motion;using typename Base::Eta;using typename Base::Residual;using typename Base::Coeff;
 GridRefinedSteering(Model model,double duration,flask_residual::Options options={}):Base(model,duration,options){
  for(int j=0;j<Base::P;j++){Coeff c=Coeff::Zero();c[j]=1;auto curve=this->curve(Eta::Zero(),Eta::Zero(),c);basis_.col(j)=Eigen::Map<const Eigen::Matrix<double,NC,1>>(curve.coefficients.data());}
 }
 Motion connect(const Eta& a,const Residual& ra,const Eta& b,const Residual& rb,const Coeff& seed=Coeff::Zero()){
  auto out=Base::connect(a,ra,b,rb,seed);int rollouts=0,updates=0,phases=0;
  for(int level=0;out.status==flask_residual::Status::IntegrationMismatch&&level<4;level++){
   auto options=this->options();options.steps*=1<<(level+1);if(options.steps>1000000)break;
   // A failed legacy-basis root need not expose canonical coefficients. Recover
   // the actual output curve in THIS basis, rather than reinterpreting its c.
   auto zero=this->curve(a,b,Coeff::Zero());auto difference=(out.curve.coefficients-zero.coefficients).eval();
   Eigen::Matrix<double,NC,1> target=Eigen::Map<const Eigen::Matrix<double,NC,1>>(difference.data());
   Coeff warm=basis_.colPivHouseholderQr().solve(target);
   if(!warm.allFinite()||(basis_*warm-target).norm()>1e-7*(1+target.norm()))break;
   if(int(finer_.size())<=level)finer_.push_back(std::make_unique<Base>(this->model(),this->duration(),options));
   rollouts+=out.rollouts;updates+=out.updates;phases+=out.solver_phases;
   out=finer_[level]->connect(a,ra,b,rb,warm);
  }
  out.rollouts+=rollouts;out.updates+=updates;out.solver_phases+=phases;return out;
 }
};
}
