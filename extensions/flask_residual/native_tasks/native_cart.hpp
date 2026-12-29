#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>

namespace flask_planning {
// Exact smooth coefficients extracted from the native DMControl MjModel.
// Commands are the repository native simulate() force interface, in newtons.
struct NativeCart {
 static constexpr int Outputs=1,Order=2,Residuals=2,Inputs=1;
 static constexpr bool Affine=false;
 double total_mass=0,coupling=0,inertia=0,g=0,cart_damping=0,pole_damping=0,low=0,high=0,track=0;
 double physics_dt=.01;
 static constexpr bool HasNativeFlow=true;
 void check()const{if(!(total_mass>0&&coupling>0&&inertia>0&&g>0&&low<high&&track>0&&total_mass*inertia>coupling*coupling))throw std::invalid_argument("Invalid native cart coefficients");}
 template<class S> void equations(const Eigen::Matrix<S,2,1>& q,const Eigen::Matrix<S,2,1>& qd,Eigen::Matrix<S,2,2>& M,Eigen::Matrix<S,2,1>& h)const{
  using std::sin;using std::cos;
  M(0,0)=total_mass;M(0,1)=M(1,0)=coupling*cos(q[1]);M(1,1)=inertia;
  h[0]=-coupling*sin(q[1])*qd[1]*qd[1]+cart_damping*qd[0];h[1]=-coupling*g*sin(q[1])+pole_damping*qd[1];
 }
 template<class S> Eigen::Matrix<S,4,1> join(const Eigen::Matrix<S,1,2>& e,const Eigen::Matrix<S,2,1>& r)const{Eigen::Matrix<S,4,1> x;x<<e[0],r[0],e[1],r[1];return x;}
 void encode(const Eigen::Vector4d& x,Eigen::Matrix<double,1,2>& e,Eigen::Vector2d& r)const{e<<x[0],x[2];r<<x[1],x[3];}
 template<class S> Eigen::Matrix<S,2,1> rate(const Eigen::Matrix<S,1,2>& e,const Eigen::Matrix<S,1,1>& v,const Eigen::Matrix<S,2,1>& r)const{
  auto x=join(e,r);Eigen::Matrix<S,2,2>M;Eigen::Matrix<S,2,1>h;equations(Eigen::Matrix<S,2,1>(x.template head<2>()),Eigen::Matrix<S,2,1>(x.template tail<2>()),M,h);
  Eigen::Matrix<S,2,1> out;out<<r[1],-(M(1,0)*v[0]+h[1])/M(1,1);return out;
 }
 double control(const Eigen::Matrix<double,1,2>& e,const Eigen::Matrix<double,1,1>& v,const Eigen::Vector2d& r)const{
  auto x=join(e,r);Eigen::Matrix2d M;Eigen::Vector2d h;equations(Eigen::Vector2d(x.head<2>()),Eigen::Vector2d(x.tail<2>()),M,h);return M(0,0)*v[0]+M(0,1)*rate(e,v,r)[1]+h[0];
 }
 bool input_valid(const Eigen::Matrix<double,1,1>& u)const{return u.allFinite()&&u[0]>=low&&u[0]<=high;}
 bool state_valid(const Eigen::Matrix<double,1,2>& e,const Eigen::Vector2d& r)const{return e.allFinite()&&r.allFinite()&&std::abs(e[0])<=track;}
 bool valid(const Eigen::Matrix<double,1,2>& e,const Eigen::Matrix<double,1,1>& v,const Eigen::Vector2d& r)const{Eigen::Matrix<double,1,1> u;u<<control(e,v,r);return state_valid(e,r)&&input_valid(u);}
 Eigen::Vector4d dynamics(const Eigen::Vector4d& x,double u)const{
  Eigen::Matrix2d M;Eigen::Vector2d h;equations(Eigen::Vector2d(x.head<2>()),Eigen::Vector2d(x.tail<2>()),M,h);Eigen::Vector2d force(u,0);Eigen::Vector4d dx;dx.head<2>()=x.tail<2>();dx.tail<2>()=M.inverse()*(force-h);return dx;
 }
 template<class Check> Eigen::Vector4d physical_step_checked(Eigen::Vector4d x,double u,double hold,Check&& check_state)const{
  if(!std::isfinite(hold)||hold<=0||!std::isfinite(physics_dt)||physics_dt<=0)throw std::invalid_argument("Invalid native integration clock");
  int n=std::max(1,int(std::ceil(hold/physics_dt-1e-9)));double h=hold/n;
  for(int i=0;i<n;i++){
   // The actual DMControl model selects MuJoCo RK4 at physics_dt.
   // This is its declared discrete flow, not an arbitrary finer-grid surrogate.
   Eigen::Vector4d k1=dynamics(x,u),mid1=x+h*.5*k1,k2=dynamics(mid1,u),mid2=x+h*.5*k2,k3=dynamics(mid2,u),end=x+h*k3,k4=dynamics(end,u);
   check_state(mid1);check_state(mid2);check_state(end);
   x+=h/6*(k1+2*k2+2*k3+k4);check_state(x);
  }
  return x;
 }
 Eigen::Vector4d physical_step(const Eigen::Vector4d& x,double u,double hold)const{return physical_step_checked(x,u,hold,[](const Eigen::Vector4d&){});}
};
}
