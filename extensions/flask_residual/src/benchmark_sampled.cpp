#include "flask_residual/sampled_decode.hpp"
#include "models.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace flask_residual;using namespace flask_residual::examples;
int main(int argc,char**argv){
 if(argc<2){std::cerr<<"Usage: benchmark_sampled SAVED_PATHS [OUTPUT_TRACES]\n";return 2;}
 std::ifstream in(argv[1]);if(!in){std::cerr<<"Cannot read saved paths\n";return 2;}std::ofstream traces;if(argc>2)traces.open(argv[2]);int id,n;Mechanical2 m;using Solver=Connector<Mechanical2>;using Curve=Solver::Curve;
 while(in>>id>>n){Eigen::Vector4d initial,goal;for(double& x:initial)in>>x;for(double& x:goal)in>>x;
  std::vector<Curve> curves(n);std::vector<Solver::Motion> motions(n);
  for(int k=0;k<n;k++){auto& motion=motions[k];in>>motion.curve.duration;for(int j=0;j<motion.curve.coefficients.size();j++)in>>motion.curve.coefficients.data()[j];for(double& x:motion.source)in>>x;for(double& x:motion.target)in>>x;for(double& x:motion.correction)in>>x;curves[k]=motion.curve;}
  SampledOptions o;auto plan=decode_sampled(m,curves,initial,o);double err=-1,replay=-1;
  if(plan.valid){err=(plan.terminal-goal).norm();replay=(replay_sampled(m,plan)-goal).norm();}
  std::function<bool(const Eigen::Vector4d&)> bounds=[&](const Eigen::Vector4d& x){Eigen::Matrix<double,1,2> e;Eigen::Vector2d r;m.encode(x,e,r);return std::abs(e[0])<=.25&&std::abs(e[1])<=.5&&std::abs(r[0])<=.2&&std::abs(r[1])<=.5;};
  auto result=refine_sampled(m,curves,initial,goal,{},bounds);
  if(traces&&result.success){auto final=replay_sampled(m,result.plan);auto arr=[&](const auto& x){traces<<"[";for(int j=0;j<x.size();j++){if(j)traces<<",";traces<<x[j];}traces<<"]";};traces<<std::setprecision(17)<<"{\"model\":\"repo_cart_collocated\",\"cohort\":\"hard_saved_paths\",\"case\":"<<id<<",\"dt\":"<<result.plan.holds.front().seconds<<",\"initial\":";arr(initial);traces<<",\"goal\":";arr(goal);traces<<",\"final\":";arr(final);traces<<",\"commands\":[";for(size_t j=0;j<result.plan.holds.size();j++){if(j)traces<<",";arr(result.plan.holds[j].command);}traces<<"]}\n";}
  std::cout<<std::setprecision(17)<<"{\"case\":"<<id<<",\"valid\":"<<(plan.valid?"true":"false")<<",\"planned_error\":"<<err<<",\"replayed_error\":"<<replay<<",\"decode_us\":"<<plan.seconds*1e6<<",\"refined\":"<<(result.success?"true":"false")<<",\"refined_error\":"<<(std::isfinite(result.physical_error)?result.physical_error:-1)<<",\"refinement_us\":"<<result.seconds*1e6<<",\"reference_source_shift\":"<<result.reference_source_shift<<",\"reference_terminal_shift\":"<<result.reference_terminal_shift<<",\"updates\":"<<result.updates<<",\"rollouts\":"<<result.rollouts<<",\"failure\":\""<<result.failure<<"\"}\n";
 }
}
