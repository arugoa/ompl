#include "models.hpp"
#include <random>
#include <iostream>
#include <iomanip>
using namespace flask_residual::examples;
template<class X>void array(const X& x){std::cout<<"[";for(int i=0;i<x.size();i++){if(i)std::cout<<",";std::cout<<x.data()[i];}std::cout<<"]";}
int main(){std::cout<<std::setprecision(17);std::mt19937 rng(83012);std::uniform_real_distribution<double>random(-.3,.3);
 for(auto plant:{Mechanical2::Plant::RepoCart,Mechanical2::Plant::RepoAcrobot,Mechanical2::Plant::DFKIPendubot,Mechanical2::Plant::DFKIAcrobot})for(bool local:{false,true})for(int i=0;i<100;i++){
  Mechanical2 m;m.plant=plant;m.noncollocated=local;Eigen::Vector4d x;for(int j=0;j<4;j++)x[j]=random(rng);
  double u=2*random(rng);auto f=m.dynamics(x,u);Eigen::Matrix<double,1,2>e;Eigen::Vector2d r;m.encode(x,e,r);Eigen::Matrix<double,1,1>v;v<<f[m.output()+2];auto rd=m.rate<double>(e,v,r);
  std::cout<<"{\"kind\":"<<int(plant)<<",\"local\":"<<(local?"true":"false")<<",\"x\":";array(x);std::cout<<",\"u\":"<<u<<",\"dx\":";array(f);std::cout<<",\"r_rate\":";array(rd);std::cout<<",\"decoded_u\":"<<m.control(e,v,r)<<"}\n";
 }
 for(int i=0;i<100;i++){TowedMass m;Eigen::Matrix<double,8,1>x;for(int j=0;j<8;j++)x[j]=random(rng);Eigen::Vector2d u;u<<random(rng),random(rng);auto f=m.dynamics(x,u);
 std::cout<<"{\"kind\":4,\"x\":";array(x);std::cout<<",\"u\":";array(u);std::cout<<",\"dx\":";array(f);std::cout<<"}\n";}
 for(int i=0;i<100;i++){PlanarQuad m;Eigen::Matrix<double,6,1>x;for(int j=0;j<6;j++)x[j]=random(rng);Eigen::Vector2d u;u<<4.9+random(rng),4.9+random(rng);auto f=m.dynamics(x,u);
 std::cout<<"{\"kind\":5,\"x\":";array(x);std::cout<<",\"u\":";array(u);std::cout<<",\"dx\":";array(f);std::cout<<"}\n";}
}
