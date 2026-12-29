#include "flask_residual/affine_connector.hpp"
#include "models.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <iomanip>
using namespace flask_residual;using namespace flask_residual::examples;
int main(){
 Options o;o.integration=Integration::AnalyticalRK4;o.verify_grid=true;o.endpoint_tolerance=1e-9;TowedMass m;
 auto t=std::chrono::steady_clock::now();Connector<TowedMass> rk(m,.6,o);double rk_setup=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
 t=std::chrono::steady_clock::now();AffineConnector<TowedMass> exact(m,.6,o);double exact_setup=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
 using S=Connector<TowedMass>;std::mt19937 random(20261228);std::normal_distribution<double> normal(0,1);
 for(int i=0;i<1000;i++){
  S::Eta a,b;S::Residual ra,rb;S::Coeff c;for(int j=0;j<a.size();j++){a.data()[j]=.025*normal(random);b.data()[j]=.025*normal(random);}for(int j=0;j<ra.size();j++)ra[j]=.015*normal(random);for(int j=0;j<c.size();j++)c[j]=.2*normal(random);
  rb=exact.rollout(exact.curve(a,b,c),ra,64).back();
  auto begin=std::chrono::steady_clock::now();auto x=rk.connect(a,ra,b,rb);double rt=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
  begin=std::chrono::steady_clock::now();auto y=exact.connect(a,ra,b,rb);double et=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
  std::cout<<std::setprecision(17)<<"{\"case\":"<<i<<",\"rk4_success\":"<<(x.success()?"true":"false")<<",\"exact_success\":"<<(y.success()?"true":"false")<<",\"rk4_us\":"<<rt<<",\"exact_us\":"<<et<<",\"rk4_setup_us\":"<<rk_setup<<",\"exact_setup_us\":"<<exact_setup<<",\"exact_error\":"<<y.endpoint_error<<",\"rk4_error_on_exact_flow\":"<<(x.success()?(exact.rollout(x.curve,ra,64).back()-rb).norm():-1)<<"}\n";
 }
}
