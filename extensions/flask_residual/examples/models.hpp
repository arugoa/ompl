// SPDX-License-Identifier: BSD-3-Clause
// Equations and parameter provenance are recorded in SOURCES.md.
#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <stdexcept>
namespace flask_residual::examples {
template<class S> double scalar_value(const S& x) {if constexpr(std::is_arithmetic_v<S>)return x;else return x.value();}

struct Mechanical2 {
  static constexpr int Outputs=1,Order=2,Residuals=2,Inputs=1;
  static constexpr bool Affine=false;
  enum class Plant { RepoCart,RepoAcrobot,DFKIPendubot,DFKIAcrobot };
  Plant plant=Plant::RepoCart; bool noncollocated=false;
  std::string label="repo_cart_collocated";
  int actuated()const{return (plant==Plant::RepoAcrobot||plant==Plant::DFKIAcrobot)?1:0;}
  int output()const{return noncollocated?1-actuated():actuated();}
  double limit()const{return (plant==Plant::DFKIPendubot||plant==Plant::DFKIAcrobot)?6.:15.;}
  bool input_valid(const Eigen::Matrix<double,1,1>& u)const{return u.allFinite()&&std::abs(u[0])<=limit();}
  template<class S> void equations(const Eigen::Matrix<S,2,1>& q,const Eigen::Matrix<S,2,1>& qd,Eigen::Matrix<S,2,2>& mass,Eigen::Matrix<S,2,1>& bias)const {
    using std::sin;using std::cos;
    if(plant==Plant::RepoCart) {
      mass(0,0)=1.3;mass(0,1)=mass(1,0)=.15*cos(q[1]);mass(1,1)=.075;
      bias[0]=-.15*sin(q[1])*qd[1]*qd[1];bias[1]=-1.4715*sin(q[1]);
    } else {
      bool external=(plant==Plant::DFKIPendubot||plant==Plant::DFKIAcrobot);
      double m1=external?.5593806151425046:1.,m2=external?.6043459469186889:1.;
      double l1=external?.3:1.,r1=external?.3:.5,r2=external?.18377686083653508:.5;
      double I1=external?.053470810264216295:1./3,I2=external?.02392374528789766:1./3;
      double h=m2*l1*r2;
      mass(0,0)=I1+I2+m2*l1*l1+2*h*cos(q[1]);
      mass(0,1)=mass(1,0)=I2+h*cos(q[1]);mass(1,1)=I2;
      bias[0]=-2*h*sin(q[1])*qd[0]*qd[1]-h*sin(q[1])*qd[1]*qd[1]+9.81*(m1*r1*sin(q[0])+m2*(l1*sin(q[0])+r2*sin(q[0]+q[1])));
      bias[1]=h*sin(q[1])*qd[0]*qd[0]+9.81*m2*r2*sin(q[0]+q[1]);
    }
  }
  template<class S> Eigen::Matrix<S,4,1> join(const Eigen::Matrix<S,1,2>& eta,const Eigen::Matrix<S,2,1>& r)const {
    Eigen::Matrix<S,4,1> x;int y=output(),s=1-y;
    x[y]=eta(0,0);x[s]=r[0];x[y+2]=eta(0,1);x[s+2]=r[1];return x;
  }
  void encode(const Eigen::Vector4d& x,Eigen::Matrix<double,1,2>& eta,Eigen::Vector2d& r)const {
    int y=output(),s=1-y;eta<<x[y],x[y+2];r<<x[s],x[s+2];
  }
  template<class S> S acceleration(const Eigen::Matrix<S,1,2>& eta,const Eigen::Matrix<S,1,1>& v,const Eigen::Matrix<S,2,1>& r)const {
    auto x=join(eta,r);Eigen::Matrix<S,2,2> M;Eigen::Matrix<S,2,1> h;
    equations(Eigen::Matrix<S,2,1>(x.template head<2>()),Eigen::Matrix<S,2,1>(x.template tail<2>()),M,h);
    int u=1-actuated(),y=output(),s=1-y;
    if(std::abs(scalar_value(M(u,s)))<(noncollocated?.01:1e-10))throw std::domain_error("singular analytical chart");
    return -(M(u,y)*v[0]+h[u])/M(u,s);
  }
  template<class S> Eigen::Matrix<S,2,1> rate(const Eigen::Matrix<S,1,2>& eta,const Eigen::Matrix<S,1,1>& v,const Eigen::Matrix<S,2,1>& r)const {
    Eigen::Matrix<S,2,1> f;f<<r[1],acceleration(eta,v,r);return f;
  }
  double control(const Eigen::Matrix<double,1,2>& eta,const Eigen::Matrix<double,1,1>& v,const Eigen::Vector2d& r)const {
    auto x=join(eta,r);Eigen::Matrix2d M;Eigen::Vector2d h;equations(Eigen::Vector2d(x.head<2>()),Eigen::Vector2d(x.tail<2>()),M,h);
    return M(actuated(),output())*v[0]+M(actuated(),1-output())*acceleration(eta,v,r)+h[actuated()];
  }
  bool state_valid(const Eigen::Matrix<double,1,2>& eta,const Eigen::Vector2d& r)const {
    auto x=join(eta,r);
    if(!x.allFinite()||x.tail<2>().cwiseAbs().maxCoeff()>40.||x.head<2>().cwiseAbs().maxCoeff()>20.)return false;
    if(plant==Plant::RepoCart&&std::abs(x[0])>2.)return false;
    if(noncollocated){Eigen::Matrix2d M;Eigen::Vector2d h;equations(Eigen::Vector2d(x.head<2>()),Eigen::Vector2d(x.tail<2>()),M,h);if(std::abs(M(1-actuated(),1-output()))<.01)return false;}
    return true;
  }
  bool valid(const Eigen::Matrix<double,1,2>& eta,const Eigen::Matrix<double,1,1>& v,const Eigen::Vector2d& r)const {
    return state_valid(eta,r)&&std::abs(control(eta,v,r))<=limit();
  }
  Eigen::Vector4d dynamics(const Eigen::Vector4d& x,double force)const {
    Eigen::Matrix2d M;Eigen::Vector2d h;equations(Eigen::Vector2d(x.head<2>()),Eigen::Vector2d(x.tail<2>()),M,h);
    Eigen::Vector2d tau=Eigen::Vector2d::Zero();tau[actuated()]=force;
    Eigen::Vector4d f;f.head<2>()=x.tail<2>();f.tail<2>()=M.inverse()*(tau-h);return f;
  }
};
struct TowedMass {
  static constexpr int Outputs=2,Order=2,Residuals=4,Inputs=2;static constexpr bool Affine=true;
  std::string label="repo_towed_mass";
  bool input_valid(const Eigen::Vector2d& u)const{return u.allFinite()&&u.cwiseAbs().maxCoeff()<=10.;}
  void encode(const Eigen::Matrix<double,8,1>& x,Eigen::Matrix2d& e,Eigen::Vector4d& r)const{e<<x.head<2>(),x.segment<2>(4);r<<x.segment<2>(2),x.tail<2>();}
  template<class S> Eigen::Matrix<S,4,1> rate(const Eigen::Matrix<S,2,2>& eta,const Eigen::Matrix<S,2,1>&,const Eigen::Matrix<S,4,1>& r)const {
    Eigen::Matrix<S,4,1> f;f.template head<2>()=r.template tail<2>();f.template tail<2>()=4*(eta.col(0)-r.template head<2>())+.4*(eta.col(1)-r.template tail<2>());return f;
  }
  Eigen::Vector2d control(const Eigen::Matrix2d& eta,const Eigen::Vector2d& v,const Eigen::Vector4d& r)const {return v+4*(eta.col(0)-r.head<2>())+.4*(eta.col(1)-r.tail<2>());}
  bool valid(const Eigen::Matrix2d& eta,const Eigen::Vector2d& v,const Eigen::Vector4d& r)const {return eta.allFinite()&&r.allFinite()&&eta.cwiseAbs().maxCoeff()<10&&r.cwiseAbs().maxCoeff()<10&&control(eta,v,r).cwiseAbs().maxCoeff()<=10.;}
  bool state_valid(const Eigen::Matrix2d& eta,const Eigen::Vector4d& r)const {return eta.allFinite()&&r.allFinite()&&eta.cwiseAbs().maxCoeff()<10&&r.cwiseAbs().maxCoeff()<10;}
  Eigen::Matrix<double,8,1> join(const Eigen::Matrix2d& eta,const Eigen::Vector4d& r)const {Eigen::Matrix<double,8,1>x;x<<eta.col(0),r.head<2>(),eta.col(1),r.tail<2>();return x;}
  Eigen::Matrix<double,8,1> dynamics(const Eigen::Matrix<double,8,1>& x,const Eigen::Vector2d& u)const {
    Eigen::Vector2d spring=4*(x.head<2>()-x.segment<2>(2))+.4*(x.segment<2>(4)-x.tail<2>());
    Eigen::Matrix<double,8,1> f;f<<x.tail<4>(),u-spring,spring;return f;
  }
};
struct FlatDoubleIntegrator {
  static constexpr int Outputs=1,Order=2,Residuals=0,Inputs=1;static constexpr bool Affine=true;
  template<class S> Eigen::Matrix<S,0,1> rate(const Eigen::Matrix<S,1,2>&,const Eigen::Matrix<S,1,1>&,const Eigen::Matrix<S,0,1>&)const {return {};}
  bool valid(const Eigen::Matrix<double,1,2>& e,const Eigen::Matrix<double,1,1>& v,const Eigen::Matrix<double,0,1>&)const {return e.allFinite()&&v.allFinite()&&std::abs(v[0])<=10.;}
  bool state_valid(const Eigen::Matrix<double,1,2>& e,const Eigen::Matrix<double,0,1>&)const{return e.allFinite();}
};
// MIT planar quadrotor equations, using the LOCAL partial output (z,pitch).
// Residual is horizontal position/velocity; native actions are two rotor forces.
struct PlanarQuad {
  static constexpr int Outputs=2,Order=2,Residuals=2,Inputs=2;static constexpr bool Affine=false;
  std::string label="mit_planar_quad_partial";
  bool input_valid(const Eigen::Vector2d& u)const{return u.allFinite()&&u.minCoeff()>=0&&u.maxCoeff()<=15.;}
  void encode(const Eigen::Matrix<double,6,1>& x,Eigen::Matrix2d& e,Eigen::Vector2d& r)const{e<<x[1],x[4],x[2],x[5];r<<x[0],x[3];}
  template<class S> Eigen::Matrix<S,2,1> rate(const Eigen::Matrix<S,2,2>& e,const Eigen::Matrix<S,2,1>& v,const Eigen::Matrix<S,2,1>& r)const {
    using std::sin;using std::cos;
    if(std::abs(scalar_value(cos(e(1,0))))<.25)throw std::domain_error("quad pitch chart singularity");
    Eigen::Matrix<S,2,1> f;f<<r[1],-(v[0]+9.81)*sin(e(1,0))/cos(e(1,0));return f;
  }
  Eigen::Vector2d control(const Eigen::Matrix2d& e,const Eigen::Vector2d& v,const Eigen::Vector2d&)const {
    double total=(v[0]+9.81)/std::cos(e(1,0)),difference=.01*v[1]/.25;
    return Eigen::Vector2d((total+difference)/2,(total-difference)/2);
  }
  bool state_valid(const Eigen::Matrix2d& e,const Eigen::Vector2d& r)const{return e.allFinite()&&r.allFinite()&&std::abs(e(1,0))<1.2&&e.cwiseAbs().maxCoeff()<5&&r.cwiseAbs().maxCoeff()<5;}
  bool valid(const Eigen::Matrix2d& e,const Eigen::Vector2d& v,const Eigen::Vector2d& r)const {auto u=control(e,v,r);return state_valid(e,r)&&u.minCoeff()>=0&&u.maxCoeff()<=15.;}
  Eigen::Matrix<double,6,1> join(const Eigen::Matrix2d& e,const Eigen::Vector2d& r)const {Eigen::Matrix<double,6,1>x;x<<r[0],e(0,0),e(1,0),r[1],e(0,1),e(1,1);return x;}
  Eigen::Matrix<double,6,1> dynamics(const Eigen::Matrix<double,6,1>& x,const Eigen::Vector2d& u)const {
    Eigen::Matrix<double,6,1> f;f<<x.tail<3>(),-(u[0]+u[1])*std::sin(x[2]),(u[0]+u[1])*std::cos(x[2])-9.81,.25*(u[0]-u[1])/.01;return f;
  }
};
struct InvariantResidual {
  static constexpr int Outputs=1,Order=2,Residuals=1,Inputs=1;static constexpr bool Affine=true;
  template<class S> Eigen::Matrix<S,1,1> rate(const Eigen::Matrix<S,1,2>&,const Eigen::Matrix<S,1,1>&,const Eigen::Matrix<S,1,1>&)const {return Eigen::Matrix<S,1,1>::Zero();}
  bool valid(const Eigen::Matrix<double,1,2>&,const Eigen::Matrix<double,1,1>&,const Eigen::Matrix<double,1,1>&)const {return true;}
  bool state_valid(const Eigen::Matrix<double,1,2>&,const Eigen::Matrix<double,1,1>&)const{return true;}
};
} // namespace
