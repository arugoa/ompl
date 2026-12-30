/*
 * BSD 3-Clause License
 *
 * Copyright (c) 2026, flask_residual contributors
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/* Author: arugoa */

#ifndef OMPL_BASE_SPACES_FLAT_RESIDUAL_STEERING_
#define OMPL_BASE_SPACES_FLAT_RESIDUAL_STEERING_

#include <Eigen/Dense>
#include <unsupported/Eigen/AutoDiff>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ompl::base::residual
{
    /** \brief Residual flow convention used by the local endpoint map. */
    enum class Integration
    {
        Euler,
        RK4,
        ExactAffine
    };
    /** \brief Alternative coordinates for the same endpoint-null polynomial family. */
    enum class Basis
    {
        BoundaryBumps,
        IntegratedLegendre
    };
    /** \brief Local solve outcome; rejection does not prove global infeasibility. */
    enum class SteeringStatus
    {
        Success,
        InvalidInput,
        RankDeficient,
        NoConvergence,
        InvalidTrajectory,
        IntegrationMismatch
    };
    /** \brief Stable diagnostic text for a local solve outcome. */
    inline const char *name(SteeringStatus s)
    {
        switch (s)
        {
            case SteeringStatus::Success:
                return "success";
            case SteeringStatus::InvalidInput:
                return "invalid_input";
            case SteeringStatus::RankDeficient:
                return "rank_deficient_local_correction";
            case SteeringStatus::NoConvergence:
                return "correction_budget_exhausted";
            case SteeringStatus::IntegrationMismatch:
                return "integration_grid_mismatch";
            default:
                return "invalid_trajectory";
        }
    }
    /** \brief Bounded local solver settings; no scene, task or execution policy is stored here. */
    struct SteeringOptions
    {
        /** \brief Number of residual integration intervals. */
        int steps = 64;
        /** \brief Maximum nonlinear correction iterations. */
        int updates = 4;
        /** \brief Maximum line-search halvings per iteration. */
        int backtracks = 4;
        /** \brief Maximum scaled residual endpoint error. */
        double endpointTolerance = 1e-8;
        /** \brief Relative singular-value cutoff for the endpoint Jacobian. */
        double rankRelative = 1e-10;
        /** \brief Euclidean bound on one coefficient correction. */
        double maxCoefficientStep = 100.;
        /** \brief Recheck the returned curve on a twice-finer residual grid. */
        bool verifyGrid = false;
        /** \brief Weight local corrections by output-derivative effort. */
        bool minimumEffort = true;
        /** \brief Try a bounded coefficient-norm/boundary-bump solve after local stagnation. */
        bool feasibilityFallback = true;
        /** \brief Maximum scaled endpoint error on the finer verification grid. */
        double gridTolerance = 1e-5;
        /** \brief Declared numerical flow; exact affine flow requires AffineSteering. */
        Integration integration = Integration::Euler;
        /** \brief Endpoint-null output-polynomial basis. */
        Basis basis = Basis::IntegratedLegendre;
    };
    /** \brief Evaluate a thresholded SVD solve, including one-dimensional systems.
     * A single singular direction is evaluated as its outer product. This
     * avoids fixed-maximum-one-row Eigen temporaries; larger systems retain
     * their fixed-size SVD solve expressions.
     */
    template <class Svd, class Rhs>
    auto solveLeastSquares(const Svd &svd, const Rhs &rhs)
    {
        using Matrix = typename Svd::MatrixType;
        if constexpr (Matrix::RowsAtCompileTime == 1 || Matrix::ColsAtCompileTime == 1)
        {
            Eigen::Matrix<double, Matrix::ColsAtCompileTime, Rhs::ColsAtCompileTime> result;
            result.setZero(svd.matrixV().rows(), rhs.cols());
            if (svd.rank())
            {
                const Eigen::Matrix<double, 1, Rhs::ColsAtCompileTime> projection =
                    svd.matrixU().leftCols(1).transpose() * rhs;
                result.noalias() = svd.matrixV().leftCols(1) * (projection / svd.singularValues()[0]);
            }
            return result;
        }
        else
            return svd.solve(rhs).eval();
    }
    /** \brief Falling factorial used for polynomial derivative coefficients. */
    inline double falling(int n, int k)
    {
        double a = 1.;
        for (int j = 0; j < k; j++)
            a *= n - j;
        return a;
    }
    /** \brief Binomial coefficient for polynomial basis construction. */
    inline double choose(int n, int k)
    {
        return falling(n, k) / falling(k, k);
    }
    /** \brief Detect an optional model-supplied batched trajectory validity check. */
    template <class M, class Curve, class Rows, class = void>
    struct HasBatchValidity : std::false_type
    {
    };
    /** \brief Specialization for models providing a batched trajectory predicate. */
    template <class M, class Curve, class Rows>
    struct HasBatchValidity<M, Curve, Rows,
                            std::void_t<decltype(std::declval<const M &>().isMotionValid(
                                std::declval<const Curve &>(), std::declval<const Rows &>()))>> : std::true_type
    {
    };

    /** \brief Normalized-time output polynomial with uniform derivative order. */
    template <int D, int Q, int L>
    struct OutputPolynomial
    {
        /** \brief Maximum polynomial degree in normalized time. */
        static constexpr int DEGREE = 2 * Q + L - 1;
        /** \brief Ascending normalized-time powers, one row per output. */
        Eigen::Matrix<double, D, DEGREE + 1> coefficients = Eigen::Matrix<double, D, DEGREE + 1>::Zero();
        /** \brief Positive duration in the model's time units. */
        double duration = 1.;
        /** \brief Evaluate output derivatives zero through Q at the supplied time. */
        Eigen::Matrix<double, D, Q + 1> evaluate(double time) const
        {
            Eigen::Matrix<double, D, Q + 1> out;
            double s = time / duration;
            for (int d = 0; d < D; d++)
                for (int j = 0; j <= Q; j++)
                {
                    double v = 0.;
                    for (int p = DEGREE; p >= j; p--)
                        v = v * s + coefficients(d, p) * falling(p, j);
                    out(d, j) = v / std::pow(duration, j);
                }
            return out;
        }
        /** \brief Integrate squared highest-derivative norm with exact polynomial quadrature. */
        double effort() const
        {
            // Positive Gaussian quadrature is exact for the polynomial integrand in
            // real arithmetic and avoids cancellation in power-moment cost sums.
            constexpr int N = DEGREE - Q + 1;
            static const auto rule = []()
            {
                Eigen::MatrixXd jacobi = Eigen::MatrixXd::Zero(N, N);
                for (int i = 1; i < N; i++)
                    jacobi(i - 1, i) = jacobi(i, i - 1) = i / std::sqrt(4. * i * i - 1);
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(jacobi);
                Eigen::Matrix<double, N, 2> result;
                for (int i = 0; i < N; i++)
                {
                    result(i, 0) = (eig.eigenvalues()[i] + 1) / 2;
                    result(i, 1) = std::pow(eig.eigenvectors()(0, i), 2);
                }
                return result;
            }();
            double energy = 0;
            for (int i = 0; i < N; i++)
                energy += rule(i, 1) * evaluate(duration * rule(i, 0)).col(Q).squaredNorm();
            return duration * energy;
        }
    };

    /** \brief Fixed-duration output steering with carried residual dynamics.
     * \tparam Model A supplied analytical normal form; see residualPlanning.md.
     * \tparam L Number of endpoint-null basis polynomials per output.
     * Each result preserves the output endpoint jets and numerically closes the
     * residual endpoint. A failed bounded local solve is not an infeasibility proof.
     * Mutable shooting workspaces are per instance: use one solver per planning thread.
     */
    template <class Model,
              int L = (Model::RESIDUAL_DIMENSION + Model::OUTPUT_DIMENSION - 1) / Model::OUTPUT_DIMENSION + 2>
    class Steering
    {
    public:
        static constexpr int D = Model::OUTPUT_DIMENSION, Q = Model::OUTPUT_ORDER, R = Model::RESIDUAL_DIMENSION,
                             P = D * L;
        static_assert(D > 0 && Q > 0 && Q <= 8 && L > 0, "Positive dimensions; tested numerical order range 1..8");
        using Eta = Eigen::Matrix<double, D, Q>;
        using Residual = Eigen::Matrix<double, R, 1>;
        using Coeff = Eigen::Matrix<double, P, 1>;
        using Jacobian = Eigen::Matrix<double, R, P>;
        using Curve = OutputPolynomial<D, Q, L>;
        using Derivatives = Eigen::Matrix<double, P, 1>;
        using AD = Eigen::AutoDiffScalar<Derivatives>;
        template <class S>
        using EtaT = Eigen::Matrix<S, D, Q>;
        template <class S>
        using InputT = Eigen::Matrix<S, D, 1>;
        template <class S>
        using RestT = Eigen::Matrix<S, R, 1>;
        /** \brief An owned output curve, residual samples and local solve diagnostics. */
        struct Motion
        {
            /** \brief Boundary-preserving output polynomial. */
            Curve curve;
            /** \brief Initial residual used for the entire forward rollout. */
            Residual source;
            /** \brief Requested residual endpoint. */
            Residual target;
            /** \brief Solved endpoint-null coefficients. */
            Coeff correction = Coeff::Zero();
            /** \brief Carried residual at each integration-grid node, including endpoints. */
            std::vector<Residual> residual;
            /** \brief Local numerical outcome. */
            SteeringStatus status = SteeringStatus::InvalidInput;
            /** \brief Number of correction updates. */
            int updates = 0;
            /** \brief Number of endpoint/sample rollouts. */
            int rollouts = 0;
            /** \brief Last computed endpoint-Jacobian rank. */
            int rank = 0;
            /** \brief Number of bounded solver phases, including an optional fallback. */
            int solverPhases = 1;
            /** \brief Scaled infinity-norm endpoint residual. */
            double endpointError = std::numeric_limits<double>::infinity();
            /** \brief Scaled endpoint residual on the finer verification grid. */
            double verificationError = 0.;
            /** \brief Flow convention used for this result. */
            Integration integration = Integration::Euler;
            /** \brief Whether numerical endpoint and sampled validity checks passed. */
            bool success() const
            {
                return status == SteeringStatus::Success;
            }
        };
        /** \brief Cache polynomial tables for this fixed model, duration and residual units. */
        Steering(Model model, double duration, SteeringOptions options = {}, Residual units = Residual::Ones())
          : model_(std::move(model)), duration_(duration), options_(options), units_(units)
        {
            if (!std::isfinite(duration_) || duration_ <= 0 || options_.steps < 1 || options_.steps > 1000000 ||
                options_.updates < 0 || options_.backtracks < 1 || !std::isfinite(options_.endpointTolerance) ||
                options_.endpointTolerance <= 0 || !std::isfinite(options_.maxCoefficientStep) ||
                options_.maxCoefficientStep <= 0 || !std::isfinite(options_.gridTolerance) ||
                options_.gridTolerance <= 0 || !std::isfinite(options_.rankRelative) || options_.rankRelative <= 0 ||
                options_.rankRelative >= 1 ||
                (options_.integration != Integration::Euler && options_.integration != Integration::RK4 &&
                 options_.integration != Integration::ExactAffine) ||
                (options_.basis != Basis::BoundaryBumps && options_.basis != Basis::IntegratedLegendre))
                throw std::invalid_argument("Invalid connector duration/options");
            if (!units_.allFinite() || (units_.array() <= 0).any())
                throw std::invalid_argument("Positive finite residual units required");
            if (options_.integration == Integration::ExactAffine)
                throw std::invalid_argument("Use AffineSteering for the exact continuous affine flow");
            makeTables();
            prepared_.resize(2 * options_.steps + 1);
            if constexpr (Model::IS_AFFINE && R > 0)
            {
                prepare(Eta::Zero(), Eta::Zero());
                auto z = shoot<AD>(Coeff::Zero(), Residual::Zero());
                for (int i = 0; i < R; i++)
                    affineJacobian_.row(i) = z[i].derivatives().transpose() / units_[i];
                if (!affineJacobian_.allFinite())
                    throw std::domain_error("Nonfinite affine endpoint Jacobian");
                Jacobian weighted = affineJacobian_ * whitener_;
                if (!weighted.allFinite())
                    throw std::domain_error("Nonfinite weighted affine Jacobian");
                Eigen::JacobiSVD<Jacobian> svd(weighted, Eigen::ComputeFullU | Eigen::ComputeFullV);
                svd.setThreshold(options_.rankRelative);
                affineMinimum_ = whitener_ * solveLeastSquares(svd, Eigen::Matrix<double, R, R>::Identity());
            }
        }
        /** \brief Return the fixed analytical model. */
        const Model &model() const
        {
            return model_;
        }
        /** \brief Return the local numerical solver settings. */
        const SteeringOptions &options() const
        {
            return options_;
        }
        /** \brief Return the fixed connection duration. */
        double duration() const
        {
            return duration_;
        }
        // One connector/workspace per planning thread. Returned motions own their data.
        /** \brief Preserve endpoint jets and solve for the complete residual endpoint. */
        Motion connect(const Eta &a, const Residual &ra, const Eta &b, const Residual &rb,
                       const Coeff &warm = Coeff::Zero())
        {
            auto out = solve(a, ra, b, rb, warm, options_.minimumEffort);
            if constexpr (!Model::IS_AFFINE && R > 0)
                if (options_.minimumEffort && options_.feasibilityFallback &&
                    out.status == SteeringStatus::NoConvergence)
                {
                    // A declared bounded FEASIBILITY fallback retains the coefficient-norm solver's root
                    // branches instead of treating a failed minimum-effort linearization as
                    // unreachability. Native controls, dynamics and validity are unchanged.
                    SteeringOptions fallbackOptions = options_;
                    fallbackOptions.minimumEffort = false;
                    fallbackOptions.feasibilityFallback = false;
                    fallbackOptions.basis = Basis::BoundaryBumps;
                    Steering alternate(model_, duration_, fallbackOptions, units_);
                    auto fallback = alternate.connect(a, ra, b, rb);
                    if (fallback.success())
                    {
                        auto seed = curve(a, b, Coeff::Zero());
                        auto transform = basis_.colPivHouseholderQr();
                        for (int d = 0; d < D; d++)
                        {
                            Eigen::Matrix<double, L, 1> c = transform.solve(
                                (fallback.curve.coefficients.row(d) - seed.coefficients.row(d)).transpose());
                            for (int l = 0; l < L; l++)
                                fallback.correction[l * D + d] = c[l];
                        }
                        if ((curve(a, b, fallback.correction).coefficients - fallback.curve.coefficients).norm() >
                            1e-7 * (1 + fallback.curve.coefficients.norm()))
                            fallback.status = SteeringStatus::InvalidTrajectory;
                    }
                    fallback.updates += out.updates;
                    fallback.rollouts += out.rollouts;
                    fallback.solverPhases = 2;
                    return fallback;
                }
            return out;
        }

    private:
        /** \brief Apply bounded shooting and validity checks in the selected coefficient metric. */
        Motion solve(const Eta &a, const Residual &ra, const Eta &b, const Residual &rb, const Coeff &warm,
                     bool minimumEffort)
        {
            Motion result;
            result.source = ra;
            result.target = rb;
            result.integration = options_.integration;
            if (!a.allFinite() || !b.allFinite() || !ra.allFinite() || !rb.allFinite() || !warm.allFinite())
                return result;
            prepare(a, b);
            Coeff c = warm;
            try
            {
                if constexpr (R > 0)
                {
                    Residual e = (shoot<double>(c, ra) - rb).cwiseQuotient(units_);
                    result.rollouts++;
                    if constexpr (Model::IS_AFFINE)
                        if (minimumEffort)
                        {
                            // Global minimum output effort IN THIS FIXED-T FINITE BASIS for the
                            // declared affine numerical endpoint map. Also valid for warm starts.
                            c = affineMinimum_ * (affineJacobian_ * c - e);
                            e = (shoot<double>(c, ra) - rb).cwiseQuotient(units_);
                            result.rollouts++;
                            result.updates = 1;
                        }
                    for (int it = 0; e.template lpNorm<Eigen::Infinity>() > options_.endpointTolerance; it++)
                    {
                        if (!e.allFinite())
                        {
                            result.status = SteeringStatus::InvalidTrajectory;
                            return result;
                        }
                        if (it >= options_.updates)
                        {
                            result.status = SteeringStatus::NoConvergence;
                            result.correction = c;
                            result.endpointError = e.template lpNorm<Eigen::Infinity>();
                            return result;
                        }
                        Jacobian J;
                        if constexpr (Model::IS_AFFINE)
                            J = affineJacobian_;
                        else
                        {
                            auto z = shoot<AD>(c, ra);
                            result.rollouts++;
                            for (int i = 0; i < R; i++)
                                J.row(i) = z[i].derivatives().transpose() / units_[i];
                        }
                        if (!J.allFinite())
                        {
                            result.status = SteeringStatus::InvalidTrajectory;
                            return result;
                        }
                        Jacobian system = minimumEffort ? Jacobian(J * whitener_) : J;
                        if (!system.allFinite())
                        {
                            result.status = SteeringStatus::InvalidTrajectory;
                            return result;
                        }
                        Eigen::JacobiSVD<Jacobian> svd(system, Eigen::ComputeFullU | Eigen::ComputeFullV);
                        svd.setThreshold(options_.rankRelative);
                        result.rank = svd.rank();
                        if (!result.rank)
                        {
                            result.status = SteeringStatus::RankDeficient;
                            result.endpointError = e.template lpNorm<Eigen::Infinity>();
                            return result;
                        }
                        Coeff delta;
                        if (minimumEffort)
                            delta = whitener_ * solveLeastSquares(svd, Residual(J * c - e)) - c;
                        else
                            delta = solveLeastSquares(svd, -e);
                        if (!delta.allFinite())
                        {
                            result.status = SteeringStatus::RankDeficient;
                            return result;
                        }
                        if (delta.norm() > options_.maxCoefficientStep)
                            delta *= options_.maxCoefficientStep / delta.norm();
                        bool improved = false;
                        for (int line = 0; line < options_.backtracks; line++)
                        {
                            Coeff candidate = c + std::ldexp(1., -line) * delta;
                            Residual next = (shoot<double>(candidate, ra) - rb).cwiseQuotient(units_);
                            result.rollouts++;
                            if (next.allFinite() && next.squaredNorm() < e.squaredNorm())
                            {
                                c = candidate;
                                e = next;
                                improved = true;
                                break;
                            }
                        }
                        result.updates = it + 1;
                        if (!improved)
                        {
                            result.status =
                                (result.rank < R ? SteeringStatus::RankDeficient : SteeringStatus::NoConvergence);
                            result.correction = c;
                            result.endpointError = e.template lpNorm<Eigen::Infinity>();
                            return result;
                        }
                    }
                }
                result.correction = c;
                result.curve = curve(a, b, c);
                if ((result.curve.evaluate(0).template leftCols<Q>() - a).norm() > 1e-8 * (1 + a.norm()) ||
                    (result.curve.evaluate(duration_).template leftCols<Q>() - b).norm() > 1e-8 * (1 + b.norm()))
                {
                    result.status = SteeringStatus::InvalidTrajectory;
                    return result;
                }
                shoot<double>(c, ra, &result.residual);
                result.rollouts++;
                if constexpr (R > 0)
                    result.endpointError =
                        (result.residual.back() - rb).cwiseQuotient(units_).template lpNorm<Eigen::Infinity>();
                else
                    result.endpointError = 0.;
                if (!std::isfinite(result.endpointError) || result.endpointError > options_.endpointTolerance)
                {
                    result.status = SteeringStatus::NoConvergence;
                    return result;
                }
                if (!isTrajectoryValid(result.curve, result.residual))
                {
                    result.status = SteeringStatus::InvalidTrajectory;
                    return result;
                }
                if (options_.verifyGrid)
                {
                    auto fine = rollout(result.curve, ra, 2 * options_.steps);
                    if constexpr (R > 0)
                        result.verificationError =
                            (fine.back() - rb).cwiseQuotient(units_).template lpNorm<Eigen::Infinity>();
                    if (result.verificationError > options_.gridTolerance)
                    {
                        result.status = SteeringStatus::IntegrationMismatch;
                        return result;
                    }
                    if (!isTrajectoryValid(result.curve, fine))
                    {
                        result.status = SteeringStatus::InvalidTrajectory;
                        return result;
                    }
                }
                result.status = SteeringStatus::Success;
            }
            catch (const std::domain_error &)
            {
                result.status = SteeringStatus::InvalidTrajectory;
            }
            return result;
        }

    public:
        // Diagnostic/reference: exact same model, source and curve, specified grid.
        /** \brief Propagate the supplied curve from the supplied residual without resets. */
        std::vector<Residual> rollout(const Curve &curve, const Residual &source, int steps) const
        {
            if (steps < 1 || curve.duration != duration_)
                throw std::invalid_argument("Positive rollout grid and matching curve duration required");
            std::vector<Residual> rows;
            rows.reserve(steps + 1);
            rows.push_back(source);
            double h = duration_ / steps;
            for (int i = 0; i < steps; i++)
            {
                auto evaluate = [&](double t, const Residual &r)
                {
                    auto j = curve.evaluate(t);
                    return model_.template rate<double>(Eta(j.template leftCols<Q>()), InputT<double>(j.col(Q)), r);
                };
                Residual r = rows.back(), next;
                if (options_.integration == Integration::Euler)
                    next = r + h * evaluate(i * h, r);
                else
                {
                    Residual k1 = evaluate(i * h, r), k2 = evaluate((i + .5) * h, r + h * .5 * k1),
                             k3 = evaluate((i + .5) * h, r + h * .5 * k2), k4 = evaluate((i + 1) * h, r + h * k3);
                    next = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
                }
                if (!next.allFinite())
                    throw std::domain_error("Nonfinite residual rollout");
                rows.push_back(next);
            }
            return rows;
        }
        /** \brief Differentiate the residual endpoint with respect to nullspace coefficients. */
        Jacobian terminalSensitivity(const Eta &a, const Eta &b, const Coeff &c, const Residual &source)
        {
            prepare(a, b);
            Jacobian J;
            if constexpr (R > 0)
            {
                auto value = shoot<AD>(c, source);
                for (int i = 0; i < R; i++)
                    J.row(i) = value[i].derivatives().transpose();
            }
            return J;
        }
        /** \brief Return the positive metric for output-derivative correction effort. */
        const Eigen::Matrix<double, P, P> &effortMetric() const
        {
            return effortMetric_;
        }
        /** \brief Compute correction effort in the selected polynomial basis. */
        double correctionEffort(const Coeff &c) const
        {
            return c.dot(effortMetric_ * c);
        }
        // Relative first-order KKT residual in effort-whitened coordinates. This is
        // a numerical stationarity diagnostic, not a sufficient global-optimum test.
        /** \brief Return an equality KKT diagnostic; this is not a global optimality certificate. */
        double stationarity(const Motion &m)
        {
            if constexpr (R == 0)
                return m.correction.norm();
            else
            {
                Eta a = m.curve.evaluate(0).template leftCols<Q>(),
                    b = m.curve.evaluate(duration_).template leftCols<Q>();
                Jacobian J = terminalSensitivity(a, b, m.correction, m.source);
                for (int i = 0; i < R; i++)
                    J.row(i) /= units_[i];
                Jacobian W = J * whitener_;
                Coeff z = whitener_.template triangularView<Eigen::Upper>().solve(m.correction);
                Eigen::JacobiSVD<Eigen::Matrix<double, P, R>> svd(W.transpose(),
                                                                  Eigen::ComputeFullU | Eigen::ComputeFullV);
                svd.setThreshold(options_.rankRelative);
                Residual lambda = solveLeastSquares(svd, -z);
                return (z + W.transpose() * lambda).norm() / (1 + z.norm());
            }
        }
        // Optional bounded nonlinear effort polishing. Feasibility and actual decoded
        // validity are rechecked by connect(); retain the best feasible motion.
        /** \brief Retain a feasible lower-effort motion after bounded nonlinear correction. */
        Motion polish(Motion best, int iterations = 12, double tolerance = 1e-7)
        {
            if (!best.success() || iterations < 0 || !std::isfinite(tolerance) || tolerance <= 0)
                return best;
            if constexpr (R > 0)
                for (int it = 0; it < iterations; it++)
                {
                    if (stationarity(best) <= tolerance)
                        break;
                    Eta a = best.curve.evaluate(0).template leftCols<Q>(),
                        b = best.curve.evaluate(duration_).template leftCols<Q>();
                    Jacobian J = terminalSensitivity(a, b, best.correction, best.source);
                    for (int i = 0; i < R; i++)
                        J.row(i) /= units_[i];
                    Eigen::JacobiSVD<Jacobian> svd(J * whitener_, Eigen::ComputeFullU | Eigen::ComputeFullV);
                    svd.setThreshold(options_.rankRelative);
                    Coeff delta = whitener_ * solveLeastSquares(svd, Residual(J * best.correction)) - best.correction;
                    bool improved = false;
                    for (int line = 0; line < options_.backtracks; line++)
                    {
                        auto candidate = connect(a, best.source, b, best.target,
                                                 Coeff(best.correction + std::ldexp(1., -line) * delta));
                        if (candidate.success() &&
                            correctionEffort(candidate.correction) < correctionEffort(best.correction) * (1 - 1e-12))
                        {
                            best = std::move(candidate);
                            improved = true;
                            break;
                        }
                    }
                    if (!improved)
                        break;
                }
            return best;
        }
        /** \brief Check finite values and the caller-supplied validity predicate along the samples. */
        bool isTrajectoryValid(const Curve &curve, const std::vector<Residual> &rows) const
        {
            if (rows.size() < 2 || !curve.coefficients.allFinite())
                return false;
            for (const auto &r : rows)
                if (!r.allFinite())
                    return false;
            if constexpr (HasBatchValidity<Model, Curve, std::vector<Residual>>::value)
                return model_.isMotionValid(curve, rows);
            else
            {
                for (size_t i = 0; i < rows.size(); i++)
                {
                    auto j = curve.evaluate(curve.duration * i / (rows.size() - 1));
                    if (!j.allFinite() ||
                        !model_.isValid(Eta(j.template leftCols<Q>()), InputT<double>(j.col(Q)), rows[i]))
                        return false;
                }
                return true;
            }
        }
        /** \brief Construct the endpoint-preserving output polynomial for these coefficients. */
        Curve curve(const Eta &a, const Eta &b, const Coeff &c) const
        {
            Curve out;
            out.duration = duration_;
            for (int d = 0; d < D; d++)
            {
                Eigen::Matrix<double, 2 * Q, 1> endpoints;
                for (int j = 0; j < Q; j++)
                {
                    endpoints[j] = a(d, j) * std::pow(duration_, j);
                    endpoints[Q + j] = b(d, j) * std::pow(duration_, j);
                }
                out.coefficients.row(d).template head<2 * Q>() = (hermite_ * endpoints).transpose();
                for (int l = 0; l < L; l++)
                    out.coefficients.row(d) += (basis_.col(l) * c[l * D + d]).transpose();
            }
            return out;
        }

    private:
        /** \brief Duration-scaled polynomial derivative tables at one integration abscissa. */
        struct Table
        {
            /** \brief Hermite endpoint-to-jet map. */
            Eigen::Matrix<double, Q + 1, 2 * Q> h;
            /** \brief Endpoint-null coefficient-to-jet map. */
            Eigen::Matrix<double, Q + 1, L> b;
        };
        /** \brief Boundary-dependent polynomial seed at one integration abscissa. */
        struct Prepared
        {
            /** \brief Output derivatives before endpoint-null corrections. */
            Eigen::Matrix<double, D, Q + 1> seed;
        };
        /** \brief Supplied analytical rate and validity predicates. */
        Model model_;
        /** \brief Fixed positive connection duration. */
        double duration_;
        /** \brief Bounded solve and numerical flow settings. */
        SteeringOptions options_;
        /** \brief Positive scales for residual endpoint errors. */
        Residual units_;
        /** \brief Normalized-time Hermite boundary inverse. */
        Eigen::Matrix<double, 2 * Q, 2 * Q> hermite_;
        /** \brief Normalized-time endpoint-null polynomial coefficients. */
        Eigen::Matrix<double, Curve::DEGREE + 1, L> basis_;
        /** \brief Fixed grid polynomial derivative maps. */
        std::vector<Table> tables_;
        /** \brief Per-connection endpoint-dependent polynomial seeds. */
        std::vector<Prepared> prepared_;
        /** \brief Cached scaled Jacobian for a declared affine rate. */
        Jacobian affineJacobian_;
        /** \brief Cached effort-weighted inverse for the affine numerical endpoint map. */
        Eigen::Matrix<double, P, R> affineMinimum_;
        /** \brief Positive output-effort metric and its inverse square root. */
        Eigen::Matrix<double, P, P> effortMetric_, whitener_;
        /** \brief Prepare boundary, nullspace and effort maps for the fixed grid. */
        void makeTables()
        {
            Eigen::Matrix<double, 2 * Q, 2 * Q> H = Eigen::Matrix<double, 2 * Q, 2 * Q>::Zero();
            for (int j = 0; j < Q; j++)
            {
                H(j, j) = falling(j, j);
                for (int p = j; p < 2 * Q; p++)
                    H(Q + j, p) = falling(p, j);
            }
            hermite_ = H.fullPivLu().inverse();
            basis_.setZero();
            // Both bases span the same endpoint-null polynomial space. Integrated
            // shifted Legendre polynomials diagonalize the ACTUAL output-effort metric:
            // d^q b_l/ds^q=sqrt(2(q+l)+1) P_{q+l}(2s-1).
            if (options_.basis == Basis::IntegratedLegendre)
            {
                for (int l = 0; l < L; l++)
                {
                    int n = Q + l;
                    for (int k = 0; k <= n; k++)
                        basis_(k + Q, l) = std::sqrt(2 * n + 1.) * std::pow(-1., n - k) * choose(n, k) *
                                           choose(n + k, k) / falling(k + Q, Q);
                }
            }
            else
                for (int l = 0; l < L; l++)
                    for (int a = 0; a <= Q; a++)
                        for (int b = 0; b <= l; b++)
                            basis_(Q + a + b, l) +=
                                choose(Q, a) * std::pow(-1., a) * choose(l, b) * std::pow(2., b) * std::pow(-1., l - b);
            effortMetric_.setZero();
            if (options_.basis == Basis::IntegratedLegendre)
                effortMetric_.diagonal().setConstant(1 / std::pow(duration_, 2 * Q - 1));
            else
                for (int l = 0; l < L; l++)
                    for (int m = 0; m < L; m++)
                    {
                        long double integral = 0;
                        for (int i = Q; i <= Curve::DEGREE; i++)
                            for (int j = Q; j <= Curve::DEGREE; j++)
                                integral += (long double)basis_(i, l) * basis_(j, m) * falling(i, Q) * falling(j, Q) /
                                            (i + j - 2 * Q + 1);
                        for (int d = 0; d < D; d++)
                            effortMetric_(l * D + d, m * D + d) = double(integral) / std::pow(duration_, 2 * Q - 1);
                    }
            if (!effortMetric_.allFinite())
                throw std::invalid_argument("Nonfinite effort metric");
            Eigen::LLT<Eigen::Matrix<double, P, P>> metric(effortMetric_);
            if (metric.info() != Eigen::Success)
                throw std::invalid_argument("Numerically singular effort basis");
            whitener_ = metric.matrixU().solve(Eigen::Matrix<double, P, P>::Identity());
            tables_.resize(2 * options_.steps + 1);
            for (int i = 0; i <= 2 * options_.steps; i++)
            {
                double s = double(i) / (2 * options_.steps);
                auto &t = tables_[i];
                t.h.setZero();
                t.b.setZero();
                for (int j = 0; j <= Q; j++)
                {
                    for (int p = 2 * Q - 1; p >= j; p--)
                        t.h.row(j) = t.h.row(j) * s + hermite_.row(p) * falling(p, j);
                    for (int col = 0; col < 2 * Q; col++)
                        t.h(j, col) *= std::pow(duration_, col % Q - j);
                    for (int p = Curve::DEGREE; p >= j; p--)
                        t.b.row(j) = t.b.row(j) * s + basis_.row(p) * falling(p, j);
                    t.b.row(j) /= std::pow(duration_, j);
                }
                if (!t.h.allFinite() || !t.b.allFinite())
                    throw std::invalid_argument("Unrepresentable polynomial derivative grid");
            }
        }
        /** \brief Update the reusable Hermite seed for one pair of boundary jets. */
        void prepare(const Eta &a, const Eta &b)
        {
            Eigen::Matrix<double, D, 2 * Q> ends;
            ends << a, b;
            for (size_t i = 0; i < prepared_.size(); i++)
                prepared_[i].seed = ends * tables_[i].h.transpose();
        }
        /** \brief Propagate the residual, optionally with coefficient sensitivities or saved samples. */
        template <class S>
        RestT<S> shoot(const Coeff &c, const Residual &source, std::vector<Residual> *saved = nullptr) const
        {
            RestT<S> r = source.template cast<S>();
            if constexpr (!std::is_same_v<S, double>)
                for (int i = 0; i < R; i++)
                    r[i].derivatives().setZero();
            auto at = [&](int index, const RestT<S> &rest) -> RestT<S>
            {
                Eigen::Matrix<S, D, Q + 1> j;
                for (int d = 0; d < D; d++)
                    for (int k = 0; k <= Q; k++)
                    {
                        double value = prepared_[index].seed(d, k);
                        for (int l = 0; l < L; l++)
                            value += tables_[index].b(k, l) * c[l * D + d];
                        if constexpr (std::is_same_v<S, double>)
                            j(d, k) = value;
                        else
                        {
                            j(d, k).value() = value;
                            j(d, k).derivatives().setZero();
                            for (int l = 0; l < L; l++)
                                j(d, k).derivatives()[l * D + d] = tables_[index].b(k, l);
                        }
                    }
                return model_.template rate<S>(EtaT<S>(j.template leftCols<Q>()), InputT<S>(j.col(Q)), rest);
            };
            if (saved)
            {
                saved->clear();
                saved->reserve(options_.steps + 1);
                saved->push_back(source);
            }
            double h = duration_ / options_.steps;
            for (int i = 0; i < options_.steps; i++)
            {
                if (options_.integration == Integration::Euler)
                    r += h * at(2 * i, r);
                else
                {
                    RestT<S> k1 = at(2 * i, r), k2 = at(2 * i + 1, RestT<S>(r + h * .5 * k1)),
                             k3 = at(2 * i + 1, RestT<S>(r + h * .5 * k2)), k4 = at(2 * i + 2, RestT<S>(r + h * k3));
                    r += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
                }
                if (saved)
                {
                    Residual row;
                    for (int j = 0; j < R; j++)
                    {
                        if constexpr (std::is_same_v<S, double>)
                            row[j] = r[j];
                        else
                            row[j] = r[j].value();
                    }
                    saved->push_back(row);
                }
            }
            return r;
        }
    };
}  // namespace ompl::base::residual

#endif
