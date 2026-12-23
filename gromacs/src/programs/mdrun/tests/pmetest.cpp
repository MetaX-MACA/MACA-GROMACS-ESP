/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2016- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 * \brief
 * This implements basic PME sanity tests for end-to-end mdrun simulations.
 * It runs the input system with PME for several steps (on CPU and GPU, if available),
 * and checks the reciprocal and conserved energies.
 *
 * \author Aleksei Iupinov <a.yupinov@gmail.com>
 * \author Mark Abraham <mark.j.abraham@gmail.com>
 * \ingroup module_mdrun_integration_tests
 */
#include "gmxpre.h"

#include "config.h"

#include <cstdlib>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include "gromacs/ewald/pme.h"
#include "gromacs/gpu_utils/capabilities.h"
#include "gromacs/hardware/device_management.h"
#include "gromacs/hardware/hw_info.h"
#include "gromacs/taskassignment/taskassignment.h"
#include "gromacs/trajectory/energyframe.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/basenetwork.h"
#include "gromacs/utility/cstringutil.h"
#include "gromacs/utility/enumerationhelpers.h"
#include "gromacs/utility/message_string_collector.h"
#include "gromacs/utility/real.h"
#include "gromacs/utility/stringutil.h"

#include "testutils/cmdlinetest.h"
#include "testutils/mpitest.h"
#include "testutils/naming.h"
#include "testutils/refdata.h"
#include "testutils/testasserts.h"
#include "testutils/testfilemanager.h"

#include "energyreader.h"
#include "moduletest.h"
#include "simulatorcomparison.h"
#include "trajectorycomparison.h"

namespace gmx
{
namespace test
{
namespace
{

//! Enum describing the flavors of PME tests that are run
enum class PmeTestFlavor : int
{
    Basic,
    WithWalls,
    WithEsp,
    Count
};

//! Helper to print a string to describe the PME test flavor
const char* enumValueToString(const PmeTestFlavor enumValue)
{
    static constexpr gmx::EnumerationArray<PmeTestFlavor, const char*> s_names = {
        "basic",
        "with walls",
        "with ESP",
    };
    return s_names[enumValue];
}

// Paramters for parametrized test fixture: the flavor of PME test to
// run, and options for an mdrun command line.
using PmeTestParameters = std::tuple<PmeTestFlavor, std::string>;

//! Tuple of formatters to name the parameterized test cases
const NameOfTestFromTuple<PmeTestParameters> sc_testNamer{ std::make_tuple(enumValueToString, useString) };

//! Tuple of formatters to name the test-case reference data uniquely enough
const RefDataFilenameMaker<PmeTestParameters> sc_refDataFilenameMaker{
    std::make_tuple(enumValueToString, toEmptyString<std::string>)
};

/*! \brief Test fixture for end-to-end execution of PME */
class PmeTest : public MdrunTestFixture, public ::testing::WithParamInterface<PmeTestParameters>
{
public:
    PmeTest();
    ~PmeTest() override;
    //! Names of tpr files built by grompp in SetUpTestSuite to run in tests
    inline static EnumerationArray<PmeTestFlavor, std::string> s_tprFileNames;
    //! Mutex to protect creation of the TestFileManager with thread-MPI
    inline static std::mutex s_mutexForTestFileManager;
    //! Manager needed in SetUpTestSuite to handle making tpr files
    inline static std::unique_ptr<TestFileManager> s_testFileManager;
    //! Name of the system from the simulation database to use in SetupTestSuite
    inline static const std::string s_inputFile = "spc-and-methanol";
    //! Runs grompp to prepare the tpr files that are reused in the tests
    static void SetUpTestSuite();
    //! Cleans up the tpr files
    static void TearDownTestSuite();
    /*! \brief If the mdrun command line can't run on this build or
     * hardware, we should mark it as skipped and describe why. */
    static MessageStringCollector getSkipMessagesIfNecessary(const CommandLine& commandLine);
    //! Check the energies against the reference data.
    void checkEnergies(bool usePmeTuning) const;
};

PmeTest::PmeTest()
{
    // Avoid a possible error about inefficient resource assignment
    // that is potentially useful to an mdrun user and not useful when
    // trying to ensure good testing coverage on arbitrary node
    // configurations.
    setThrowForPerformanceProblems(false);
}

PmeTest::~PmeTest()
{
    // Restore the default
    setThrowForPerformanceProblems(true);
}

// static
void PmeTest::SetUpTestSuite()
{
    MdrunTestFixture::SetUpTestSuite();
    // Ensure we only make one TestFileManager per process, which
    // ensures there is no race with thread-MPI. Whichever thread gets
    // the lock first initializes s_testFileManager, and by the time
    // the rest get the lock it is already initialized.  Without
    // thread-MPI, there's only one thread, so the initialization is
    // trivial.
    {
        std::lock_guard<std::mutex> testFileManagerLock(s_mutexForTestFileManager);
        if (!s_testFileManager)
        {
            s_testFileManager = std::make_unique<TestFileManager>();
        }
    }

    const static std::unordered_map<PmeTestFlavor, std::string> sc_pmeTestFlavorExtraMdpLines = {
        { PmeTestFlavor::Basic,
          { "nsteps     = 20\n"
            "pbc        = xyz\n"
            "pme-order  = 4\n" } },
        { PmeTestFlavor::WithWalls,
          { "nsteps          = 0\n"
            "pbc             = xy\n"
            "pme-order       = 4\n"
            "nwall           = 2\n"
            "ewald-geometry  = 3dc\n"
            "wall_atomtype   = CMet H\n"
            "wall_density    = 9 9.0\n"
            "wall-ewald-zfac = 5\n" } },
        // ESP is selected purely at runtime with mdrun -esp, so the
        // mdp settings are the same as for the basic PME case, except
        // for the interpolation order: ESP with pme-order 4 cannot
        // reach the default ewald-rtol = 1e-5 accuracy and is rejected
        // at runtime, so use order 6.
        { PmeTestFlavor::WithEsp,
          { "nsteps     = 20\n"
            "pbc        = xyz\n"
            "pme-order  = 6\n" } },
    };

    // Make the tpr files for the different flavors
    for (PmeTestFlavor pmeTestFlavor : EnumerationWrapper<PmeTestFlavor>{})
    {
        SimulationRunner runner(s_testFileManager.get());
        runner.useTopGroAndNdxFromDatabase(s_inputFile);

        std::string mdpInputFileContents(
                "coulombtype     = PME\n"
                "nstcalcenergy   = 1\n"
                "nstenergy       = 1\n");
        mdpInputFileContents += sc_pmeTestFlavorExtraMdpLines.at(pmeTestFlavor);
        runner.useStringAsMdpFile(mdpInputFileContents);

        std::string tprFileNameSuffix = formatString("%s.tpr", enumValueToString(pmeTestFlavor));
        std::replace(tprFileNameSuffix.begin(), tprFileNameSuffix.end(), ' ', '_');
        runner.tprFileName_ = s_testFileManager->getTemporaryFilePath(tprFileNameSuffix).string();
        // Note that only one rank actually generates a tpr file
        runner.callGrompp();
        s_tprFileNames[pmeTestFlavor] = runner.tprFileName_;
    }
}

// static
void PmeTest::TearDownTestSuite()
{
    MdrunTestFixture::TearDownTestSuite();

    // Ensure we only clean up the TestFileManager once per process, which
    // ensures there is no race with thread-MPI.
    {
        std::lock_guard<std::mutex> testFileManagerLock(s_mutexForTestFileManager);
        s_testFileManager.reset(nullptr);
    }
}

MessageStringCollector PmeTest::getSkipMessagesIfNecessary(const CommandLine& commandLine)
{
    // Note that we can't call GTEST_SKIP() from within this method,
    // because it only returns from the current function. So we
    // collect all the reasons why the test cannot run, return them
    // and skip in a higher stack frame.

    MessageStringCollector messages;
    messages.startContext("Test is being skipped because:");

    const int numRanks = getNumberOfTestMpiRanks();

    // -npme was already required
    std::string npmeOptionArgument(commandLine.argumentOf("-npme").value());
    const int   numPmeOnlyRanks = std::stoi(npmeOptionArgument);
    messages.appendIf(numPmeOnlyRanks > 0 && numRanks == 1,
                      "it targets using PME rank(s) but the simulation is using only one rank");

    // -pme was already required
    std::string pmeOptionArgument(commandLine.argumentOf("-pme").value());
    const bool  commandLineTargetsPmeOnGpu = (pmeOptionArgument == "gpu");
    if (commandLineTargetsPmeOnGpu)
    {
        messages.appendIf(getCompatibleDevices(s_hwinfo->deviceInfoList).empty(),
                          "it targets GPU execution, but no compatible devices were detected");

        messages.appendIf(numPmeOnlyRanks == 0 && numRanks > 1,
                          "it targets GPU PME offload with multiple shared PP+PME ranks, which is "
                          "not supported");

        std::optional<std::string_view> pmeFftOptionArgument = commandLine.argumentOf("-pmefft");
        const bool                      commandLineTargetsPmeFftOnGpu =
                !pmeFftOptionArgument.has_value() || pmeFftOptionArgument.value() == "gpu";

        messages.appendIf(commandLineTargetsPmeFftOnGpu && !GpuConfigurationCapabilities::Fft,
                          "it targets GPU execution of FFT work, which is not supported in the "
                          "current build");

        std::string errorMessage;
        messages.appendIf(!pme_gpu_supports_build(&errorMessage), errorMessage);
        // A check on whether the .tpr is supported for PME on GPUs is
        // not needed, because it is supported by design.
    }

    std::optional<std::string_view> nbOptionArgument = commandLine.argumentOf("-nb");
    const bool commandLineTargetsNonbondedOnGpu = nbOptionArgument.has_value() && nbOptionArgument.value() == "gpu";
    if (commandLineTargetsNonbondedOnGpu)
    {
        messages.appendIf(!GMX_GPU, "it targets GPU execution, but this is not a GPU build");

        messages.appendIf(getCompatibleDevices(s_hwinfo->deviceInfoList).empty(),
                          "it targets GPU execution of nonbonded interactions, but no compatible "
                          "devices were detected");
    }

    // In principle, a node with MPS configured could get around this.
    // See https://gitlab.com/gromacs/gromacs/-/issues/5345
    messages.appendIf((std::getenv("GMX_ENABLE_NVSHMEM") != nullptr)
                              && (getNumberOfTestMpiRanks() > s_hwinfo->ngpu_compatible_tot),
                      "it targets multiple ranks with NVSHMEM, but that requires at least as "
                      "many GPUs as ranks");
    return messages;
}

TEST_P(PmeTest, Runs)
{
    auto [pmeTestFlavor, mdrunCommandLine] = GetParam();
    // Set up the mdrun command line
    CommandLine commandLine(splitString(mdrunCommandLine));

    // Run mdrun on the tpr file that was built in SetUpTestSuite()
    runner_.tprFileName_ = s_tprFileNames[pmeTestFlavor];

    const bool thisRankChecks = (gmx_node_rank() == 0);
    // Some indentation preserved only for reviewer convenience
    {
        // When using PME tuning on a short mdrun, nstlist needs to be set very short
        // so that the tuning might do something while the test is running.
        const bool usePmeTuning = commandLine.contains("-tunepme");
        if (usePmeTuning)
        {
            commandLine.addOption("-nstlist", 1); // a new grid every step
        }

        ASSERT_TRUE(commandLine.argumentOf("-npme").has_value())
                << "-npme argument is required for this test";
        ASSERT_TRUE(commandLine.argumentOf("-pme").has_value())
                << "-pme argument is required for this test";
        MessageStringCollector skipMessages = getSkipMessagesIfNecessary(commandLine);
        if (!skipMessages.isEmpty())
        {
            GTEST_SKIP() << skipMessages.toString();
        }

        ASSERT_EQ(0, runner_.callMdrun(commandLine));

        if (thisRankChecks)
        {
            // Check the contents of the edr file. Only the main
            // rank should do this I/O intensive operation
            checkEnergies(usePmeTuning);
        }
    }
}

void PmeTest::checkEnergies(const bool usePmeTuning) const
{
    // Some indentation preserved only for reviewer convenience
    {
        {
            TestReferenceData    refData(sc_refDataFilenameMaker(GetParam()));
            TestReferenceChecker rootChecker(refData.rootChecker());

            auto energyReader = openEnergyFileToReadTerms(
                    runner_.edrFileName_, { "Coul. recip.", "Total Energy", "Kinetic En." });
            auto conservedChecker  = rootChecker.checkCompound("Energy", "Conserved");
            auto reciprocalChecker = rootChecker.checkCompound("Energy", "Reciprocal");
            // PME tuning causes differing grids and differing
            // reciprocal energy, so we don't check against the same
            // reciprocal energy computed on the CPU
            if (usePmeTuning)
            {
                reciprocalChecker.disableUnusedEntriesCheck();
            }
            bool firstIteration = true;
            while (energyReader->readNextFrame())
            {
                const EnergyFrame& frame            = energyReader->frame();
                const std::string  stepName         = frame.frameName();
                const real         conservedEnergy  = frame.at("Total Energy");
                const real         reciprocalEnergy = frame.at("Coul. recip.");
                if (firstIteration)
                {
                    // use first step values as references for tolerance
                    const real startingKineticEnergy = frame.at("Kinetic En.");
                    /* The GPU ESP kernels accumulate the force and energy
                     * corrections in a different order of floating-point
                     * operations than the CPU implementation that generated
                     * the reference data, which slightly exceeds the default
                     * tolerance on some hardware (observed on A100), so use
                     * 3e-5 for the -esp gpu cases. */
                    const auto [pmeTestFlavor, mdrunCommandLine] = GetParam();
                    const bool useEspGpu = mdrunCommandLine.find("-esp gpu") != std::string::npos;
                    const auto conservedTolerance = relativeToleranceAsFloatingPoint(
                            startingKineticEnergy, useEspGpu ? 3e-5 : 2e-5);
                    const auto reciprocalTolerance =
                            relativeToleranceAsFloatingPoint(reciprocalEnergy, 3e-5);
                    reciprocalChecker.setDefaultTolerance(reciprocalTolerance);
                    conservedChecker.setDefaultTolerance(conservedTolerance);
                    firstIteration = false;
                }
                conservedChecker.checkReal(conservedEnergy, stepName.c_str());
                // When not using PME tuning, the reciprocal energy is
                // reproducible enough to check.
                if (!usePmeTuning)
                {
                    reciprocalChecker.checkReal(reciprocalEnergy, stepName.c_str());
                }
            }
        }
    }
}

// To keep test execution time down, we check auto and pme tuning only
// in the Basic case.
//
// Note that some of these cases can only run when there is one MPI
// rank and some require more than one MPI rank. CTest has been
// instructed to run the test binary with respectively one, two and
// four ranks, so that all tests that can run do run. The test binaries
// consider the hardware, build configuration, and rank count and skip
// those tests that they cannot run.
const auto c_reproducesEnergies = ::testing::ValuesIn(std::vector<PmeTestParameters>{ {
        // Here are all tests without a PME-only rank. These can
        // always run with a single rank, but can run with more
        // ranks when not targeting GPUs.
        // Note that an -npme argument is required.
        { PmeTestFlavor::Basic, "-notunepme -npme 0 -pme cpu" },
        { PmeTestFlavor::Basic, "-notunepme -npme 0 -pme auto" },
        { PmeTestFlavor::Basic, "-notunepme -npme 0 -pme gpu -pmefft cpu" },
        { PmeTestFlavor::Basic, "-notunepme -npme 0 -pme gpu -pmefft gpu" },
        { PmeTestFlavor::Basic, "-notunepme -npme 0 -pme gpu -pmefft auto" },
        { PmeTestFlavor::WithWalls, "-notunepme -npme 0 -pme cpu" },
        { PmeTestFlavor::WithWalls, "-notunepme -npme 0 -pme gpu -pmefft cpu" },
        { PmeTestFlavor::WithWalls, "-notunepme -npme 0 -pme gpu -pmefft gpu" },
        // ESP (-esp cpu) only supports CPU PME in this implementation, so
        // pin PME and the nonbonded interactions to the CPU: the GPU
        // nonbonded ESP correction accumulates in a different order and
        // misses the default energy tolerance on some hardware (e.g. A100)
        { PmeTestFlavor::WithEsp, "-notunepme -npme 0 -pme cpu -nb cpu -esp cpu" },
        // ESP on the GPU (-esp gpu) supports CPU or GPU FFT and CPU or GPU
        // nonbonded; pme-order 6 (from the WithEsp mdp) is a valid order
        { PmeTestFlavor::WithEsp, "-notunepme -npme 0 -pme gpu -pmefft cpu -esp gpu" },
        { PmeTestFlavor::WithEsp, "-notunepme -npme 0 -pme gpu -pmefft gpu -esp gpu" },
        { PmeTestFlavor::WithEsp, "-notunepme -npme 0 -pme gpu -pmefft cpu -nb gpu -esp gpu" },
        // Here are all tests with a PME-only rank, which requires
        // more than one total rank
        { PmeTestFlavor::Basic, "-notunepme -npme 1 -pme cpu" },
        { PmeTestFlavor::Basic, "-notunepme -npme 1 -pme auto" },
        { PmeTestFlavor::Basic, "-notunepme -npme 1 -pme gpu -pmefft cpu" },
        { PmeTestFlavor::Basic, "-notunepme -npme 1 -pme gpu -pmefft gpu" },
        { PmeTestFlavor::Basic, "-notunepme -npme 1 -pme gpu -pmefft auto" },
        { PmeTestFlavor::WithWalls, "-notunepme -npme 1 -pme cpu" },
        { PmeTestFlavor::WithWalls, "-notunepme -npme 1 -pme gpu -pmefft cpu" },
        { PmeTestFlavor::WithWalls, "-notunepme -npme 1 -pme gpu -pmefft gpu" },
        { PmeTestFlavor::WithEsp, "-notunepme -npme 1 -pme cpu -nb cpu -esp cpu" },
        { PmeTestFlavor::WithEsp, "-notunepme -npme 1 -pme gpu -pmefft cpu -esp gpu" },
        // All tests with PME tuning here
        { PmeTestFlavor::Basic, "-tunepme -npme 0 -pme cpu" },
        { PmeTestFlavor::Basic, "-tunepme -npme 0 -pme gpu -pmefft cpu" },
        { PmeTestFlavor::Basic, "-tunepme -npme 0 -pme gpu -pmefft gpu" },
} });

INSTANTIATE_TEST_SUITE_P(ReproducesEnergies, PmeTest, c_reproducesEnergies, sc_testNamer);

/*! \brief Test fixture for comparing ESP and plain PME accuracy */
class PmeEspAccuracyTest : public MdrunTestFixture
{
};

/*! \brief Test that ESP (prolate Ewald splitting) reproduces plain PME
 * energies and forces on the same system with identical grid settings.
 *
 * ESP partitions the Ewald sum differently from B-spline PME, so the
 * short-range and reciprocal Coulomb contributions differ individually;
 * only their sum (and the total/potential energies containing it) is
 * expected to agree, up to the requested ewald-rtol. */
TEST_F(PmeEspAccuracyTest, EspMatchesPmeWithinTolerances)
{
    // Use an explicit Fourier grid so that both runs use identical
    // settings (otherwise mdrun -esp recomputes the grid with its own
    // default spacing, and the comparison would mostly measure the
    // difference in grid density). pme-order 6 is used because ESP with
    // order 4 cannot reach ewald-rtol = 1e-5 accuracy.
    const std::string mdpInputFileContents("coulombtype     = PME\n"
                                           "pme-order       = 6\n"
                                           "fourier-nx      = 30\n"
                                           "fourier-ny      = 30\n"
                                           "fourier-nz      = 30\n"
                                           "nstcalcenergy   = 1\n"
                                           "nstenergy       = 1\n"
                                           "nstxout         = 0\n"
                                           "nstvout         = 0\n"
                                           "nstfout         = 1\n"
                                           "nsteps          = 1\n"
                                           "pbc             = xyz\n");

    runner_.useTopGroAndNdxFromDatabase("spc-and-methanol");
    runner_.useStringAsMdpFile(mdpInputFileContents);
    runner_.tprFileName_ = fileManager_.getTemporaryFilePath("esp_vs_pme.tpr").string();
    runner_.callGrompp();

    const auto pmeEdr = fileManager_.getTemporaryFilePath("esp_vs_pme_pme.edr");
    const auto espEdr = fileManager_.getTemporaryFilePath("esp_vs_pme_esp.edr");
    const auto pmeTrr = fileManager_.getTemporaryFilePath("esp_vs_pme_pme.trr");
    const auto espTrr = fileManager_.getTemporaryFilePath("esp_vs_pme_esp.trr");

    // Plain PME reference run
    runner_.edrFileName_                     = pmeEdr.string();
    runner_.fullPrecisionTrajectoryFileName_ = pmeTrr.string();
    ASSERT_EQ(0, runner_.callMdrun(CommandLine(splitString("-notunepme -npme 0 -pme cpu -nb cpu"))));

    // ESP run with identical settings
    runner_.edrFileName_                     = espEdr.string();
    runner_.fullPrecisionTrajectoryFileName_ = espTrr.string();
    ASSERT_EQ(0, runner_.callMdrun(CommandLine(splitString("-notunepme -npme 0 -pme cpu -nb cpu -esp cpu"))));

    // Compare energies frame by frame. The SR/reciprocal split differs
    // between ESP and PME, so compare the total Coulomb energy, plus the
    // total and potential energies that contain it.
    auto pmeReader = openEnergyFileToReadTerms(pmeEdr.string(),
                                               { "Coul. recip.", "Coulomb (SR)", "Total Energy", "Potential" });
    auto espReader = openEnergyFileToReadTerms(espEdr.string(),
                                               { "Coul. recip.", "Coulomb (SR)", "Total Energy", "Potential" });
    // Both runs target ewald-rtol = 1e-5 accuracy; in a single-precision
    // build the summation-order differences dominate, so use a somewhat
    // looser relative tolerance.
    const real relativeTolerance = GMX_DOUBLE ? 1.0e-5 : 1.0e-3;
    int        frameCount        = 0;
    while (pmeReader->readNextFrame())
    {
        ASSERT_TRUE(espReader->readNextFrame());
        const EnergyFrame& pmeFrame = pmeReader->frame();
        const EnergyFrame& espFrame = espReader->frame();
        SCOPED_TRACE(pmeFrame.frameName());
        const real pmeCoulomb = pmeFrame.at("Coul. recip.") + pmeFrame.at("Coulomb (SR)");
        const real espCoulomb = espFrame.at("Coul. recip.") + espFrame.at("Coulomb (SR)");
        EXPECT_REAL_EQ_TOL(pmeCoulomb,
                           espCoulomb,
                           relativeToleranceAsFloatingPoint(pmeCoulomb, relativeTolerance));
        EXPECT_REAL_EQ_TOL(
                pmeFrame.at("Total Energy"),
                espFrame.at("Total Energy"),
                relativeToleranceAsFloatingPoint(pmeFrame.at("Total Energy"), relativeTolerance));
        EXPECT_REAL_EQ_TOL(pmeFrame.at("Potential"),
                           espFrame.at("Potential"),
                           relativeToleranceAsFloatingPoint(pmeFrame.at("Potential"), relativeTolerance));
        frameCount++;
    }
    EXPECT_EQ(frameCount, 2);
    EXPECT_FALSE(espReader->readNextFrame());

    // Compare forces on the (two) trajectory frames
    TrajectoryFrameMatchSettings trajectoryMatchSettings{ true,
                                                          true,
                                                          true,
                                                          ComparisonConditions::NoComparison,
                                                          ComparisonConditions::NoComparison,
                                                          ComparisonConditions::MustCompare };
    TrajectoryTolerances trajectoryTolerances = TrajectoryComparison::s_defaultTrajectoryTolerances;
    // Tolerances for force comparison need to be somewhat higher than
    // the default due to summation order differences
    trajectoryTolerances.forces = relativeToleranceAsFloatingPoint(1000.0, relativeTolerance);
    TrajectoryComparison trajectoryComparison{ trajectoryMatchSettings, trajectoryTolerances };
    compareTrajectories(pmeTrr.string(), espTrr.string(), trajectoryComparison);
}

} // namespace
} // namespace test
} // namespace gmx
