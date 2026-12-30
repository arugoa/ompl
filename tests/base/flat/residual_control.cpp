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

#define BOOST_TEST_MODULE ResidualControl
#include <boost/test/unit_test.hpp>
#include "ompl/base/spaces/flat/ResidualControl.h"
#include "ResidualTestModels.h"

namespace residual = ompl::base::residual;

BOOST_AUTO_TEST_CASE(HeldEndpointRefinementAndDeterminism)
{
    using Solver = residual::Steering<LinearResidualModel>;
    residual::SteeringOptions options;
    options.integration = residual::Integration::RK4;
    options.steps = 64;
    Solver solver({}, 1., options);
    Solver::Eta a = Solver::Eta::Zero(), b = a;
    b[0] = .1;
    const auto source = Solver::Residual::Zero().eval();
    const auto curve = solver.curve(a, b, Solver::Coeff::Constant(.2));
    const auto residualGoal = solver.rollout(curve, source, 64).back();
    Eigen::Vector4d initial = Eigen::Vector4d::Zero(), goal;
    goal << b[0], b[1], residualGoal;
    residual::HeldControlRefinementOptions refinement;
    refinement.decode.holdSeconds = .05;
    refinement.physicalTolerance = 1e-5;
    const auto result = residual::refineHeldControls(LinearResidualModel{}, std::vector<Solver::Curve>{curve}, initial,
                                                     goal, refinement);
    BOOST_REQUIRE_MESSAGE(result.success, result.failure);
    BOOST_CHECK_LT(result.physicalError, 1e-5);
    const auto repeated =
        residual::decodeHeldControls(LinearResidualModel{}, result.curves, initial, refinement.decode);
    BOOST_REQUIRE(repeated.isValid);
    BOOST_REQUIRE_EQUAL(repeated.holds.size(), result.plan.holds.size());
    for (std::size_t i = 0; i < repeated.holds.size(); ++i)
    {
        BOOST_CHECK_EQUAL((repeated.holds[i].command - result.plan.holds[i].command).norm(), 0.);
        BOOST_CHECK_EQUAL(repeated.holds[i].seconds, .05);
    }
    const auto replayed = residual::replayHeldControls(LinearResidualModel{}, result.plan, 4);
    BOOST_CHECK_SMALL((replayed - goal).norm(), 1e-5);
    BOOST_CHECK(!residual::decodeHeldControls(LinearResidualModel{}, result.curves, initial).isValid);
    const std::function<bool(const Eigen::Vector4d &)> reject = [](const Eigen::Vector4d &) { return false; };
    BOOST_CHECK(
        !residual::refineHeldControls(LinearResidualModel{}, result.curves, initial, goal, refinement, reject).success);
}
