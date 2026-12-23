/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 *
 * GROMACS is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 2.1 of the License, or
 * (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * The license header can be found in the file COPYING in the root directory
 * of this project, and online at https://www.gnu.org/licenses/.
 */
/*! \internal \file
 * \brief
 * Implements gmx espify: convert PME electrostatics settings in a tpr file
 * to ESP settings of equivalent accuracy
 *
 * \author Yiqi Chen <yiqi.echo.chen@gmail.com>
 */
#include "espify.h"

#include <cstdio>

#include <memory>
#include <string>
#include <vector>

#include "gromacs/commandline/cmdlineoptionsmodule.h"
#include "gromacs/ewald/esp_parameters.h"
#include "gromacs/ewald/pme.h"
#include "gromacs/fft/calcgrid.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/options/basicoptions.h"
#include "gromacs/options/filenameoption.h"
#include "gromacs/options/ioptionscontainer.h"
#include "gromacs/options/optionfiletype.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/exceptions.h"
#include "gromacs/utility/real.h"
#include "gromacs/utility/stringutil.h"

namespace gmx
{

namespace
{

class Espify : public ICommandLineOptionsModule
{
public:
    Espify() = default;

    // From ICommandLineOptionsModule
    void init(CommandLineModuleSettings* /*settings*/) override {}
    void initOptions(IOptionsContainer* options, ICommandLineOptionsModuleSettings* settings) override;
    void optionsFinished() override {}
    int  run() override;

private:
    //! Name of input tpr file.
    std::string inputTprFileName_;
    //! Name of output tpr file.
    std::string outputTprFileName_;
    //! ESP pme-order override, if set.
    int  pmeOrder_      = 0;
    bool pmeOrderIsSet_ = false;
    //! ESP ewald-rtol override, if set.
    real ewaldRtol_      = 0;
    bool ewaldRtolIsSet_ = false;
    //! Whether to optimize for dense, strongly-charged systems.
    bool denseSystem_ = false;
};

void Espify::initOptions(IOptionsContainer* options, ICommandLineOptionsModuleSettings* settings)
{
    std::vector<const char*> desc = {
        "[THISMODULE] converts the electrostatics settings stored in a run input",
        "([REF].tpr[ref]) file tuned for standard PME into settings suitable for",
        "the ESP (prolate Ewald splitting) method with equivalent accuracy,",
        "without needing to re-run grompp.[PAR]",
        "The accuracy target (ewald-rtol) is preserved by default. The PME",
        "interpolation order is replaced by the lowest order that delivers the",
        "target accuracy with ESP, following the calibrated (order, rtol)",
        "pairing rules, and the Fourier grid is recomputed from the box using",
        "the calibrated ESP default grid spacing",
        "rcoulomb*pi/(u*get_prolate_c(ewald-rtol)), where the oversampling",
        "factor u depends on pme-order.[PAR]",
        "For dense, strongly-charged systems (pure water, ionic liquids), use",
        "[TT]-dense[tt]: the high-frequency force content in such systems is",
        "amplified by up to 1/moduli^2 near the prolate band edge, and the",
        "calibrated oversampling can then select grids with ~1e-3 force errors.",
        "With [TT]-dense[tt], pme-order defaults to 8 and the grid hugs the",
        "band edge (u ~ 1.05), which is the measured-safe configuration.[PAR]",
        "Use [TT]-order[tt] or [TT]-rtol[tt] to override the automatic choices.",
        "The output tpr is still a plain PME run input file; run it with",
        "[TT]mdrun -esp cpu[tt] or [TT]mdrun -esp gpu[tt] to activate ESP."
    };

    settings->setHelpText(desc);

    options->addOption(FileNameOption("s")
                               .filetype(OptionFileType::Topology)
                               .inputFile()
                               .required()
                               .store(&inputTprFileName_)
                               .defaultBasename("topol")
                               .description("Run input file with PME electrostatics to convert"));
    options->addOption(FileNameOption("o")
                               .filetype(OptionFileType::Topology)
                               .outputFile()
                               .required()
                               .store(&outputTprFileName_)
                               .defaultBasename("esp")
                               .description("Generated run input file for use with mdrun -esp"));
    options->addOption(IntegerOption("order")
                               .store(&pmeOrder_)
                               .storeIsSet(&pmeOrderIsSet_)
                               .description("Override the ESP pme-order (default: lowest order "
                                            "validated for the accuracy target)"));
    options->addOption(RealOption("rtol")
                               .store(&ewaldRtol_)
                               .storeIsSet(&ewaldRtolIsSet_)
                               .description("Override the accuracy target ewald-rtol (default: keep "
                                            "the value from the input file)"));
    options->addOption(BooleanOption("dense")
                               .store(&denseSystem_)
                               .description("Optimize for dense, strongly-charged systems (pure "
                                            "water, ionic liquids): pme-order 8 and a band-edge "
                                            "hugging grid"));
}

int Espify::run()
{
    t_inputrec  irInstance;
    t_inputrec* ir = &irInstance;
    gmx_mtop_t  mtop;
    t_state     state;
    read_tpx_state(inputTprFileName_, ir, &state, &mtop);

    if (ir->coulombtype != CoulombInteractionType::Pme)
    {
        GMX_THROW(InvalidInputError(
                "The input tpr does not use plain PME electrostatics; ESP requires "
                "coulombtype = PME"));
    }
    if (usingLJPme(ir->vdwtype))
    {
        GMX_THROW(InvalidInputError("ESP is not compatible with LJ-PME"));
    }

    /* The accuracy target is preserved unless the user overrides it */
    const real ewaldRtol = ewaldRtolIsSet_ ? ewaldRtol_ : ir->ewald_rtol;
    /* Choose the lowest order validated for the accuracy target unless overridden;
     * dense systems default to order 8 (see -dense). */
    const int pmeOrder = pmeOrderIsSet_ ? pmeOrder_ : (denseSystem_ ? 8 : espMinimalPmeOrder(ewaldRtol));

    if (!espOrderRtolPairingIsValid(pmeOrder, ewaldRtol))
    {
        GMX_THROW(InvalidInputError(formatString(
                "ESP with pme-order = %d does not deliver ewald-rtol = %g: use pme-order >= %d "
                "for this accuracy target, or loosen the accuracy target with -rtol.",
                pmeOrder,
                ewaldRtol,
                espMinimalPmeOrder(ewaldRtol))));
    }
    if (denseSystem_ && pmeOrder < 8)
    {
        GMX_THROW(InvalidInputError(formatString(
                "-dense requires pme-order = 8 (measured: orders 4 and 6 do not reach the "
                "force accuracy targets on dense, strongly-charged systems); got %d.",
                pmeOrder)));
    }
    if (pmeOrderIsSet_ && !espOrderRtolPairingIsCalibrated(pmeOrder, ewaldRtol))
    {
        fprintf(stderr,
                "WARNING: pme-order = %d with ewald-rtol = %g is outside the range validated "
                "by force-error measurements; the calibrated recommendation is pme-order = %d.\n",
                pmeOrder,
                ewaldRtol,
                espMinimalPmeOrder(ewaldRtol));
    }
    if (pmeOrder != 4 && pmeOrder != 6 && pmeOrder != 8)
    {
        fprintf(stderr,
                "NOTE: the ESP GPU path (-esp gpu) only supports pme-order 4, 6 and 8; "
                "order %d is restricted to -esp cpu.\n",
                pmeOrder);
    }

    /* Grid spacing: calibrated default, or band-edge hugging for dense systems */
    const real fourierSpacing = denseSystem_ ? espDenseSystemGridSpacing(ir->rcoulomb, ewaldRtol)
                                             : espDefaultGridSpacing(ir->rcoulomb, pmeOrder, ewaldRtol);
    int        nkx = 0, nky = 0, nkz = 0;
    calcFftGrid(nullptr, state.box, fourierSpacing, minimalPmeGridSize(pmeOrder), &nkx, &nky, &nkz);

    fprintf(stderr, "Converting PME electrostatics to ESP with equivalent accuracy%s:\n",
            denseSystem_ ? " (dense-system mode)" : "");
    fprintf(stderr, "  ewald-rtol:      %g -> %g\n", ir->ewald_rtol, ewaldRtol);
    fprintf(stderr, "  pme-order:       %d -> %d\n", ir->pme_order, pmeOrder);
    fprintf(stderr,
            "  fourierspacing:  %g -> %.4f nm, FFT grid: %d x %d x %d -> %d x %d x %d\n",
            ir->fourier_spacing,
            fourierSpacing,
            ir->nkx,
            ir->nky,
            ir->nkz,
            nkx,
            nky,
            nkz);
    fprintf(stderr,
            "Run the output file with mdrun -esp cpu or -esp gpu to activate ESP.\n");

    ir->ewald_rtol      = ewaldRtol;
    ir->pme_order       = pmeOrder;
    ir->fourier_spacing = fourierSpacing;
    ir->nkx             = nkx;
    ir->nky             = nky;
    ir->nkz             = nkz;

    write_tpx_state(outputTprFileName_.c_str(), ir, &state, mtop);

    return 0;
}

} // namespace

LIBGROMACS_EXPORT const char EspifyInfo::name[] = "espify";
LIBGROMACS_EXPORT const char EspifyInfo::shortDescription[] =
        "Convert PME electrostatics settings in a tpr to equivalent-accuracy ESP settings";
ICommandLineOptionsModulePointer EspifyInfo::create()
{
    return ICommandLineOptionsModulePointer(std::make_unique<Espify>());
}

} // namespace gmx
