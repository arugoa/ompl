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

#define BOOST_TEST_MODULE ResidualSteering
#include <boost/test/unit_test.hpp>
#include "ompl/base/spaces/flat/ResidualSteering.h"
#include "ompl/base/spaces/flat/ResidualBounds.h"
#include "ompl/base/spaces/flat/FlatMotion.h"
#include "ResidualTestModels.h"

namespace residual = ompl::base::residual;

namespace
{
    template <int Order>
    void checkBoundaryJets()
    {
        using Solver = residual::Steering<FlatTestModel<Order>, 3>;
        Solver solver({}, 1.7);
        typename Solver::Eta a, b;
        for (int i = 0; i < Order; ++i)
        {
            a[i] = .01 * (i + 1);
            b[i] = -.02 * (i + 1);
        }
        const auto curve = solver.curve(a, b, Solver::Coeff::Constant(.3));
        BOOST_CHECK_SMALL((curve.evaluate(0.).template leftCols<Order>() - a).norm(), 1e-7);
        BOOST_CHECK_SMALL((curve.evaluate(1.7).template leftCols<Order>() - b).norm(), 1e-6);
    }
}  // namespace

BOOST_AUTO_TEST_CASE(EndpointJetsAndAuthorPolynomial)
{
    checkBoundaryJets<1>();
    checkBoundaryJets<2>();
    checkBoundaryJets<4>();
    using Solver = residual::Steering<FlatTestModel<2>>;
    Solver solver({}, .7);
    Solver::Eta a, b;
    a << .01, .02;
    b << -.02, .01;
    const auto curve = solver.curve(a, b, Solver::Coeff::Zero());
    const auto author = ompl::base::FixedDurationSteering(2, .7).steer(a.transpose(), b.transpose());
    BOOST_REQUIRE(author);
    for (int i = 0; i <= 16; ++i)
        for (unsigned int derivative = 0; derivative <= 2; ++derivative)
        {
            Eigen::VectorXd expected(1);
            author->evaluate(.7 * i / 16, derivative, expected);
            BOOST_CHECK_SMALL(curve.evaluate(.7 * i / 16)(0, derivative) - expected[0], 1e-10);
        }
}

BOOST_AUTO_TEST_CASE(EndpointSensitivitiesAndCarriedSource)
{
    residual::SteeringOptions options;
    options.integration = residual::Integration::RK4;
    options.steps = 32;
    options.updates = 12;
    using Solver = residual::Steering<NonlinearResidualModel>;
    Solver solver({}, .7, options);
    Solver::Eta a, b;
    a << .01, .02;
    b << -.02, .01;
    Solver::Residual source(.03, -.02);
    const Solver::Coeff coefficients = Solver::Coeff::Constant(.1);
    const auto jacobian = solver.terminalSensitivity(a, b, coefficients, source);
    for (int i = 0; i < coefficients.size(); ++i)
    {
        auto plus = coefficients, minus = coefficients;
        plus[i] += 1e-5;
        minus[i] -= 1e-5;
        const Solver::Residual finiteDifference = (solver.rollout(solver.curve(a, b, plus), source, 32).back() -
                                                   solver.rollout(solver.curve(a, b, minus), source, 32).back()) /
                                                  2e-5;
        BOOST_CHECK_SMALL((finiteDifference - jacobian.col(i)).norm(), 1e-7);
    }
    const auto target = solver.rollout(solver.curve(a, b, coefficients), source, 32).back();
    const auto motion = solver.connect(a, source, b, target);
    BOOST_REQUIRE(motion.success());
    const Solver::Residual changedSource = source + Solver::Residual(1e-4, -1e-4);
    const auto reconnected = solver.connect(a, changedSource, b, target, motion.correction);
    BOOST_REQUIRE(reconnected.success());
    BOOST_CHECK_EQUAL((reconnected.source - changedSource).norm(), 0.);
    BOOST_CHECK_SMALL((reconnected.residual.back() - target).norm(), 1e-8);
}

BOOST_AUTO_TEST_CASE(EulerLawAndGridMismatch)
{
    residual::SteeringOptions options;
    options.steps = 4;
    using Solver = residual::Steering<LinearResidualModel>;
    Solver solver({}, 1., options);
    Solver::Eta a = Solver::Eta::Zero(), b = a;
    b[0] = .2;
    const auto source = Solver::Residual::Zero().eval();
    const auto curve = solver.curve(a, b, Solver::Coeff::Zero());
    const auto target = solver.rollout(curve, source, 4).back();
    const auto motion = solver.connect(a, source, b, target);
    BOOST_REQUIRE(motion.success());
    for (int i = 0; i < 4; ++i)
    {
        const auto jet = motion.curve.evaluate(.25 * i);
        const auto rate = LinearResidualModel{}.rate<double>(
            Solver::Eta(jet.leftCols<2>()), Eigen::Matrix<double, 1, 1>(jet.col(2)), motion.residual[i]);
        BOOST_CHECK_SMALL((motion.residual[i + 1] - motion.residual[i] - .25 * rate).norm(), 1e-14);
    }
    options.verifyGrid = true;
    options.gridTolerance = 1e-9;
    Solver checked({}, 1., options);
    BOOST_CHECK(checked.connect(a, source, b, target).status == residual::SteeringStatus::IntegrationMismatch);
}

BOOST_AUTO_TEST_CASE(InvalidInputAndUnreachableResidual)
{
    using Solver = residual::Steering<InvariantResidualModel>;
    Solver solver({}, 1.);
    Solver::Eta a = Solver::Eta::Zero();
    BOOST_CHECK(!solver.connect(a, Solver::Residual::Zero(), a, Solver::Residual::Ones()).success());
    a[0] = std::numeric_limits<double>::quiet_NaN();
    BOOST_CHECK(solver.connect(a, Solver::Residual::Zero(), a, Solver::Residual::Zero()).status ==
                residual::SteeringStatus::InvalidInput);
    residual::SteeringOptions bad;
    bad.steps = 0;
    BOOST_CHECK_THROW(Solver({}, 1., bad), std::invalid_argument);
    BOOST_CHECK_THROW(Solver({}, 1., {}, Solver::Residual::Zero()), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(ConditionalErrorBounds)
{
    for (double rate : {0., .1, 5.})
        for (double time : {0., .6, 2.4})
        {
            const double expected =
                rate ? std::exp(rate * time) * .002 + .001 * std::expm1(rate * time) / rate : .002 + .001 * time;
            BOOST_CHECK_SMALL(residual::defectErrorBound(.002, .001, rate, time) - expected, 1e-10 * (1 + expected));
        }
    BOOST_CHECK(residual::betweenSampleClearance(.02, 1., .01, .001));
    BOOST_CHECK(!residual::betweenSampleClearance(.002, 1., .01, .001));
    BOOST_CHECK_THROW(residual::growthIntegral(-1, 1), std::invalid_argument);
}
