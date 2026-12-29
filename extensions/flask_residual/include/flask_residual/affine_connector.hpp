// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "connector.hpp"
#include <unsupported/Eigen/MatrixFunctions>
namespace flask_residual {
// Exact continuous affine residual flow for polynomial output forcing, up to
// floating-point matrix-exponential error. No residual time discretization.
// This optional header keeps matrix-exponential code out of the nonlinear path.
inline Eigen::MatrixXd affine_exponential(const Eigen::MatrixXd& a,double t){
  Eigen::MatrixXd scaled=a*t;
  if(!scaled.allFinite()||!scaled.cwiseAbs().colwise().sum().allFinite())throw std::domain_error("Unrepresentable affine exponential argument");
  Eigen::MatrixXd result=scaled.exp();
  if(!result.allFinite())throw std::domain_error("Nonfinite affine exponential");
  return result;
}
template<class Model,int L=(Model::Residuals+Model::Outputs-1)/Model::Outputs+2>
class AffineConnector {
 public:
  using Base=Connector<Model,L>;static constexpr int D=Base::D,Q=Base::Q,R=Base::R,P=Base::P;
  using Curve=typename Base::Curve;using Eta=typename Base::Eta;using Residual=typename Base::Residual;
  using Coeff=typename Base::Coeff;using Motion=typename Base::Motion;using Jacobian=typename Base::Jacobian;
  static constexpr int Z=R+D*(Curve::Degree+1)+1;
  static_assert(Model::Affine&&R>0,"Exact affine connector requires the declared jointly affine normal form");
  AffineConnector(Model model,double duration,Options options={},Residual units=Residual::Ones()):
   model_(model),T_(duration),opt_(options),units_(units),basis_(model,duration,polynomialOptions(options),units) {
    opt_.integration=Integration::AnalyticalAffine;opt_.minimum_effort=true;
    // Base owns polynomial tables/metric only. Its numerical endpoint map is
    // deliberately not used by this connector.
    A_=Eigen::MatrixXd::Zero(Z,Z);Eta e=Eta::Zero();Eigen::Matrix<double,D,1> v=Eigen::Matrix<double,D,1>::Zero();Residual r=Residual::Zero();
    auto b=model_.template rate<double>(e,v,r);A_.block(0,Z-1,R,1)=b;
    for(int j=0;j<R;j++){Residual unit=r;unit[j]=1;A_.block(0,j,R,1)=model_.template rate<double>(e,v,unit)-b;}
    for(int d=0;d<D;d++) {
      int first=R+d*(Curve::Degree+1);
      for(int j=0;j<Q;j++){Eta unit=e;unit(d,j)=1;A_.block(0,first+j,R,1)=model_.template rate<double>(unit,v,r)-b;}
      auto unit=v;unit[d]=1;A_.block(0,first+Q,R,1)=model_.template rate<double>(e,unit,r)-b;
      for(int j=0;j<Curve::Degree;j++)A_(first+j,first+j+1)=1;
    }
    if(!A_.allFinite())throw std::invalid_argument("Nonfinite affine normal form");
    endpoint_=affine_exponential(A_,T_).topRows(R);
    auto step=affine_exponential(A_,T_/(2*opt_.steps));maps_.resize(2*opt_.steps+1);
    maps_[0]=Eigen::MatrixXd::Zero(R,Z);maps_[0].leftCols(R).setIdentity();
    for(size_t i=1;i<maps_.size();i++){maps_[i]=maps_[i-1]*step;if(!maps_[i].allFinite())throw std::domain_error("Nonfinite cached affine flow");}
    Eigen::LLT<Eigen::Matrix<double,P,P>> metric(basis_.effort_metric());
    whitener_=metric.matrixU().solve(Eigen::Matrix<double,P,P>::Identity());
    for(int j=0;j<P;j++){Coeff c=Coeff::Zero();c[j]=1;auto x=augmented(basis_.curve(Eta::Zero(),Eta::Zero(),c),Residual::Zero());x[Z-1]=0;J_.col(j)=endpoint_*x;}
    scaled_=J_;for(int j=0;j<R;j++)scaled_.row(j)/=units_[j];
    if(!scaled_.allFinite())throw std::domain_error("Nonfinite continuous affine endpoint Jacobian");
    Jacobian weighted=scaled_*whitener_;if(!weighted.allFinite())throw std::domain_error("Nonfinite weighted continuous affine Jacobian");
    Eigen::JacobiSVD<Jacobian> svd(weighted,Eigen::ComputeFullU|Eigen::ComputeFullV);svd.setThreshold(opt_.rank_relative);rank_=svd.rank();
    minimum_=whitener_*svd.solve(Eigen::Matrix<double,R,R>::Identity());
  }
  const Model& model()const{return model_;}const Options& options()const{return opt_;}double duration()const{return T_;}
  Curve curve(const Eta& a,const Eta& b,const Coeff& c)const{return basis_.curve(a,b,c);}
  const Eigen::Matrix<double,P,P>& effort_metric()const{return basis_.effort_metric();}
  double correction_effort(const Coeff& c)const{return basis_.correction_effort(c);}
  Motion connect(const Eta& a,const Residual& ra,const Eta& b,const Residual& rb,const Coeff& warm=Coeff::Zero()) {
    Motion out;out.source=ra;out.target=rb;out.integration=Integration::AnalyticalAffine;out.rank=rank_;
    if(!a.allFinite()||!b.allFinite()||!ra.allFinite()||!rb.allFinite()||!warm.allFinite())return out;
    auto seed=curve(a,b,Coeff::Zero());Residual target=(rb-Residual(endpoint_*augmented(seed,ra))).cwiseQuotient(units_);
    out.correction=minimum_*target;out.curve=curve(a,b,out.correction);out.updates=1;out.rollouts=1;
    out.endpoint_error=(Residual(endpoint_*augmented(out.curve,ra))-rb).cwiseQuotient(units_).template lpNorm<Eigen::Infinity>();
    if(!std::isfinite(out.endpoint_error)||out.endpoint_error>opt_.endpoint_tolerance){out.status=Status::RankDeficient;return out;}
    if((out.curve.evaluate(0).template leftCols<Q>()-a).norm()>1e-8*(1+a.norm())||
       (out.curve.evaluate(T_).template leftCols<Q>()-b).norm()>1e-8*(1+b.norm())){out.status=Status::InvalidTrajectory;return out;}
    out.residual=rollout(out.curve,ra,opt_.steps);
    if(!valid_trajectory(out.curve,out.residual)){out.status=Status::InvalidTrajectory;return out;}
    if(opt_.verify_grid&&!valid_trajectory(out.curve,rollout(out.curve,ra,2*opt_.steps))){out.status=Status::InvalidTrajectory;return out;}
    out.status=Status::Success;return out;
  }
  std::vector<Residual> rollout(const Curve& c,const Residual& r,int steps)const {
    if(steps<1||steps>1000000||c.duration!=T_||!c.coefficients.allFinite()||!r.allFinite())throw std::invalid_argument("Invalid exact affine rollout");
    std::vector<Residual> rows;rows.reserve(steps+1);auto initial=augmented(c,r);
    if(steps==opt_.steps||steps==2*opt_.steps){int stride=2*opt_.steps/steps;for(int i=0;i<=steps;i++)rows.push_back(Residual(maps_[i*stride]*initial));}
    else {auto step=affine_exponential(A_,T_/steps);Eigen::VectorXd x=initial;rows.push_back(r);for(int i=0;i<steps;i++){x=step*x;rows.push_back(Residual(x.head(R)));}}
    for(const auto& row:rows)if(!row.allFinite())throw std::domain_error("Nonfinite affine residual");
    return rows;
  }
  bool valid_trajectory(const Curve& c,const std::vector<Residual>& r)const{return basis_.valid_trajectory(c,r);}
  Jacobian terminal_sensitivity(const Eta&,const Eta&,const Coeff&,const Residual&)const{return J_;}
 private:
  static Options polynomialOptions(Options o){if(o.steps<1||o.steps>1000000)throw std::invalid_argument("Invalid affine sampling grid");o.steps=1;o.integration=Integration::Euler;return o;}
  Model model_;double T_;Options opt_;Residual units_;Base basis_;int rank_=0;
  Eigen::MatrixXd A_,endpoint_;std::vector<Eigen::MatrixXd>maps_;
  Jacobian J_,scaled_;Eigen::Matrix<double,P,R>minimum_;Eigen::Matrix<double,P,P>whitener_;
  Eigen::VectorXd augmented(const Curve& c,const Residual& r)const {
    Eigen::VectorXd x=Eigen::VectorXd::Zero(Z);x.head(R)=r;x[Z-1]=1;
    for(int d=0;d<D;d++)for(int j=0;j<=Curve::Degree;j++)x[R+d*(Curve::Degree+1)+j]=c.coefficients(d,j)*falling(j,j)/std::pow(T_,j);
    return x;
  }
};
} // namespace flask_residual
