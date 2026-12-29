#include "flask_residual/sampled_decode.hpp"
#include "models.hpp"
#include <fstream>
#include <cassert>
#include <iostream>
using namespace flask_residual;using namespace flask_residual::examples;
struct FrozenNative {
 static constexpr int Outputs=1,Order=2,Residuals=1,Inputs=1;static constexpr bool Affine=true;
 template<class S> Eigen::Matrix<S,1,1> rate(const Eigen::Matrix<S,1,2>&,const Eigen::Matrix<S,1,1>&,const Eigen::Matrix<S,1,1>&)const{return Eigen::Matrix<S,1,1>::Zero();}
 void encode(const Eigen::Vector3d& x,Eigen::Matrix<double,1,2>& e,Eigen::Matrix<double,1,1>& r)const{e<<x[0],x[1];r<<x[2];}
 double control(const Eigen::Matrix<double,1,2>&,const Eigen::Matrix<double,1,1>& v,const Eigen::Matrix<double,1,1>&)const{return v[0];}
 Eigen::Vector3d dynamics(const Eigen::Vector3d& x,double u)const{return Eigen::Vector3d(x[1],u,0);}
 bool state_valid(const Eigen::Matrix<double,1,2>& e,const Eigen::Matrix<double,1,1>& r)const{return e.allFinite()&&r.allFinite();}
 bool input_valid(const Eigen::Matrix<double,1,1>& u)const{return u.allFinite()&&std::abs(u[0])<=10;}
};
int main(){
 std::ifstream in(std::string(FR_FIXTURES)+"/hard_cart_62.txt");assert(in);int id,n;in>>id>>n;assert(id==62&&n==3);
 Mechanical2 m;using S=Connector<Mechanical2>;Eigen::Vector4d initial,goal;for(double& x:initial)in>>x;for(double& x:goal)in>>x;
 std::vector<S::Curve> curves(n);for(auto& c:curves){in>>c.duration;for(int j=0;j<c.coefficients.size();j++)in>>c.coefficients.data()[j];double skip;for(int j=0;j<8;j++)in>>skip;}
 std::function<bool(const Eigen::Vector4d&)> bounds=[&](const Eigen::Vector4d& x){S::Eta e;S::Residual r;m.encode(x,e,r);return std::abs(e[0])<=.25&&std::abs(e[1])<=.5&&std::abs(r[0])<=.2&&std::abs(r[1])<=.5;};
 auto corrected=refine_sampled(m,curves,initial,goal,{},bounds);assert(corrected.success&&corrected.plan.valid);assert(corrected.physical_error<1e-5);
 for(int k=0;k<n-1;k++)assert(curves[k].coefficients==corrected.curves[k].coefficients);
 assert(corrected.reference_source_shift<1e-3&&corrected.reference_terminal_shift<1e-3);
 auto prefix=decode_sampled(m,std::vector<S::Curve>(curves.begin(),curves.end()-1),initial);
 for(size_t i=0;i<prefix.holds.size();i++)assert(prefix.holds[i].command==corrected.plan.holds[i].command);
 auto again=decode_sampled(m,corrected.curves,initial);assert(again.valid&&again.holds.size()==corrected.plan.holds.size());
 for(size_t i=0;i<again.holds.size();i++)assert(again.holds[i].command==corrected.plan.holds[i].command);
 std::function<bool(const Eigen::Vector4d&)> reject=[](const Eigen::Vector4d&){return false;};auto bad=refine_sampled(m,curves,initial,goal,{},reject);assert(!bad.success&&!bad.plan.valid);
 FrozenNative frozen;using F=Connector<FrozenNative>;F::Curve flat;flat.duration=.01;Eigen::Vector3d source=Eigen::Vector3d::Zero(),target(0,0,1);
 auto impossible=refine_sampled(frozen,std::vector<F::Curve>{flat},source,target);assert(!impossible.success&&impossible.failure=="sampled_rank_deficient");
 SampledOptions invalid;invalid.hold_seconds=0;assert(!decode_sampled(frozen,std::vector<F::Curve>{flat},source,invalid).valid);
 TowedMass tow;Eigen::Matrix<double,8,1> tx;tx<<1,2,3,4,5,6,7,8;Eigen::Matrix2d te;Eigen::Vector4d tr;tow.encode(tx,te,tr);assert(tow.join(te,tr)==tx);
 PlanarQuad quad;Eigen::Matrix<double,6,1> qx;qx<<1,2,.1,3,4,.2;Eigen::Matrix2d qe;Eigen::Vector2d qr;quad.encode(qx,qe,qr);assert(quad.join(qe,qr)==qx);
 std::cout<<"held-command planning: hard native error="<<corrected.physical_error<<", deterministic unchanged commands, bounds and unreachable rejection passed\n";
}
