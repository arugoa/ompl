#pragma once
#include "native_cart.hpp"
#include "flask_residual/affine_connector.hpp"
#include "grid_refined.hpp"
namespace flask_planning {
struct LinearCartWarmStart:NativeCart {
 static constexpr bool Affine=true;
 explicit LinearCartWarmStart(const NativeCart& m):NativeCart(m){}
 template<class S> Eigen::Matrix<S,2,1> rate(const Eigen::Matrix<S,1,2>&,const Eigen::Matrix<S,1,1>& v,const Eigen::Matrix<S,2,1>& r)const{
  Eigen::Matrix<S,2,1> out;out<<r[1],(coupling*g*r[0]-pole_damping*r[1]-coupling*v[0])/inertia;return out;
 }
};
// The derived upright linearization supplies ONLY initial output coefficients.
// All returned connections use the original nonlinear rate, native commands,
// bounds and fine-grid qualification. Failed warm roots retain the zero-seed
// nonlinear fallback; there is no linearized plant execution.
template<int L=4> class CartSteering:public GridRefinedSteering<NativeCart,L> {
 using Base=GridRefinedSteering<NativeCart,L>;
 flask_residual::AffineConnector<LinearCartWarmStart,L> linear_;
 public:
 using typename Base::Motion;using typename Base::Eta;using typename Base::Residual;using typename Base::Coeff;
 CartSteering(NativeCart model,double duration,flask_residual::Options options={}):Base(model,duration,options),linear_(LinearCartWarmStart(model),duration,options){}
 Motion connect(const Eta& a,const Residual& ra,const Eta& b,const Residual& rb){
  auto seed=linear_.connect(a,ra,b,rb);auto warm=Base::connect(a,ra,b,rb,seed.correction);warm.rollouts+=seed.rollouts;warm.updates+=seed.updates;warm.solver_phases++;
  if(warm.success())return warm;
  auto fallback=Base::connect(a,ra,b,rb,Coeff::Zero());fallback.rollouts+=warm.rollouts;fallback.updates+=warm.updates;fallback.solver_phases+=warm.solver_phases;return fallback;
 }
 Motion connect(const Eta& a,const Residual& ra,const Eta& b,const Residual& rb,const Coeff& warm){return Base::connect(a,ra,b,rb,warm);}
};
}
