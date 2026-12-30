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

#define BOOST_TEST_MODULE AffineResidualSteering
#include <boost/test/unit_test.hpp>
#include "ompl/base/spaces/flat/AffineResidualSteering.h"
#include "ResidualTestModels.h"

namespace residual = ompl::base::residual;

BOOST_AUTO_TEST_CASE(ExactFlowAndFiniteBasisMinimum)
{
    residual::SteeringOptions options;
    options.integration = residual::Integration::ExactAffine;
    options.steps = 7;
    options.verifyGrid = true;
    using Solver = residual::AffineSteering<LinearResidualModel>;
    Solver exact({}, .7, options);
    Solver::Eta a = Solver::Eta::Zero(), b = a;
    b[0] = .1;
    const auto source = Solver::Residual::Zero().eval();
    const auto coefficients = Solver::Coeff::Constant(.2).eval();
    const auto curve = exact.curve(a, b, coefficients);
    const auto goal = exact.rollout(curve, source, 7).back();
    for (int steps : {14, 31, 128})
        BOOST_CHECK_SMALL((exact.rollout(curve, source, steps).back() - goal).norm(), 1e-12);
    const auto motion = exact.connect(a, source, b, goal);
    BOOST_REQUIRE(motion.success());
    const auto jacobian = exact.terminalSensitivity(a, b, coefficients, source);
    const Solver::Coeff gradient = exact.effortMetric() * motion.correction;
    const Eigen::VectorXd multiplier = jacobian.transpose().colPivHouseholderQr().solve(-gradient);
    BOOST_CHECK_SMALL((gradient + jacobian.transpose() * multiplier).norm(), 1e-8);
    for (int i = 0; i < 8; ++i)
    {
        Solver::Coeff direction;
        for (int j = 0; j < direction.size(); ++j)
            direction[j] = std::sin(double((i + 1) * (j + 1)));
        const Solver::Coeff null =
            direction - jacobian.transpose() * (jacobian * jacobian.transpose()).ldlt().solve(jacobian * direction);
        BOOST_CHECK_GE(exact.correctionEffort(motion.correction + null) + 1e-10,
                       exact.correctionEffort(motion.correction));
    }
    BOOST_CHECK_THROW(residual::affineExponential(Eigen::MatrixXd::Identity(2, 2) * 1000., 1.), std::domain_error);
    LinearResidualModel invalidChart;
    invalidChart.throwOnValidity = true;
    Solver guarded(invalidChart, .7, options);
    BOOST_CHECK(!guarded.connect(a, source, b, goal).success());
}

BOOST_AUTO_TEST_CASE(NonlinearPolishingMatchesIndependentFiniteBasisOptimum)
{
    residual::SteeringOptions options;
    options.integration = residual::Integration::RK4;
    options.steps = 256;
    options.updates = 24;
    options.backtracks = 12;
    using Solver = residual::Steering<SquaredResidualModel>;
    Solver solver({}, 1., options);
    const auto zero = Solver::Eta::Zero().eval();
    const auto source = Solver::Residual::Zero().eval();
    Solver::Residual goal;
    goal << .03;
    Solver::Coeff start;
    start << 1., .6, -.5;
    const auto feasible = solver.connect(zero, source, zero, goal, start);
    BOOST_REQUIRE(feasible.success());
    const auto polished = solver.polish(feasible, 32, 1e-8);
    BOOST_REQUIRE(polished.success());
    Eigen::Matrix3d gram;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            Solver::Coeff x = Solver::Coeff::Zero(), y = x;
            x[i] = 1.;
            y[j] = 1.;
            gram(i, j) = (solver.rollout(solver.curve(zero, zero, Solver::Coeff(x + y)), source, 256).back()[0] -
                          solver.rollout(solver.curve(zero, zero, x), source, 256).back()[0] -
                          solver.rollout(solver.curve(zero, zero, y), source, 256).back()[0]) /
                         2.;
        }
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix3d> eigen(solver.effortMetric(), gram);
    BOOST_REQUIRE(eigen.info() == Eigen::Success);
    const double optimum = .03 * eigen.eigenvalues()[0];
    BOOST_CHECK_LE(solver.correctionEffort(polished.correction), solver.correctionEffort(feasible.correction) + 1e-10);
    BOOST_CHECK_LT(solver.correctionEffort(polished.correction), optimum * 1.001);
    BOOST_CHECK_SMALL(solver.stationarity(polished), 1e-4);
}
