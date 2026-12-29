#include "native_cart.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
int main(int argc,char**argv){
 if(argc!=2)return 2;std::ifstream in(argv[1]);flask_planning::NativeCart m;double dt;
 in>>m.total_mass>>m.coupling>>m.inertia>>m.g>>m.cart_damping>>m.pole_damping>>m.low>>m.high>>m.track>>dt;m.check();
 std::mt19937_64 rng(20261228);std::uniform_real_distribution<double> unit(-1,1);std::cout<<std::setprecision(17);
 for(int i=0;i<1000;i++){Eigen::Vector4d x;x<<unit(rng),3*unit(rng),2*unit(rng),2*unit(rng);double u=8*unit(rng);auto next=m.physical_step(x,u,dt);
  std::cout<<"{\"x\":[";for(int j=0;j<4;j++)std::cout<<(j?",":"")<<x[j];std::cout<<"],\"u\":"<<u<<",\"next\":[";for(int j=0;j<4;j++)std::cout<<(j?",":"")<<next[j];std::cout<<"]}\n";
 }
}
