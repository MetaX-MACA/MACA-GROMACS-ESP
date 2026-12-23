/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications, please consider that
 * scientific software is very special. Version control is crucial -
 * bugs must be traceable. We will be happy to consider code for
 * inclusion in the official distribution, but derived work must not
 * be called official GROMACS. Details are found in the README & COPYING
 * files - if they are missing, get the official version at
 * https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 * \brief
 * Implements gmx adjust-estat: patch the electrostatics settings of a tpr file
 *
 * Allows changing pme-order, ewald-rtol, fourierspacing and rcoulomb
 * in an existing run input file, e.g. to adapt a PME-tuned tpr for ESP.
 *
 * \author Yiqi Chen <yiqi.echo.chen@gmail.com>
 */
#include "adjust_estat.h"

#include <cstdio>

#include <memory>
#include <string>
#include <vector>

#include "gromacs/commandline/cmdlineoptionsmodule.h"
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
#include "gromacs/utility/vectypes.h"

namespace gmx
{

namespace
{

class AdjustEstat : public ICommandLineOptionsModule
{
public:
    AdjustEstat() = default;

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
    //! New pme-order, if set.
    int  pmeOrder_      = 0;
    bool pmeOrderIsSet_ = false;
    //! New ewald-rtol, if set.
    real ewaldRtol_      = 0;
    bool ewaldRtolIsSet_ = false;
    //! New fourierspacing, if set.
    real fourierSpacing_      = 0;
    bool fourierSpacingIsSet_ = false;
    //! New rcoulomb, if set.
    real rcoulomb_      = 0;
    bool rcoulombIsSet_ = false;
};

void AdjustEstat::initOptions(IOptionsContainer* options, ICommandLineOptionsModuleSettings* settings)
{
    std::vector<const char*> desc = {
        "[THISMODULE] patches the electrostatics settings stored in a run input",
        "([REF].tpr[ref]) file, without needing to re-run grompp. This is useful to",
        "adapt a tpr file tuned for standard PME to the ESP (prolate Ewald",
        "splitting) method, or vice versa.[PAR]",
        "The following settings can be changed: [TT]-order[tt] (pme-order),",
        "[TT]-rtol[tt] (ewald-rtol), [TT]-fs[tt] (fourierspacing) and",
        "[TT]-rcoul[tt] (rcoulomb). When the Fourier grid spacing is changed,",
        "the grid dimensions stored in the tpr are recomputed from the box.[PAR]",
        "Note that changing rcoulomb to a value smaller than rvdw also lowers",
        "rvdw, since PME requires rcoulomb >= rvdw."
    };

    settings->setHelpText(desc);

    options->addOption(FileNameOption("s")
                               .filetype(OptionFileType::Topology)
                               .inputFile()
                               .required()
                               .store(&inputTprFileName_)
                               .defaultBasename("topol")
                               .description("Run input file to modify"));
    options->addOption(FileNameOption("o")
                               .filetype(OptionFileType::Topology)
                               .outputFile()
                               .store(&outputTprFileName_)
                               .defaultBasename("tprout")
                               .description("Generated modified run input file"));
    options->addOption(IntegerOption("order")
                               .store(&pmeOrder_)
                               .storeIsSet(&pmeOrderIsSet_)
                               .description("New value for pme-order"));
    options->addOption(RealOption("rtol")
                               .store(&ewaldRtol_)
                               .storeIsSet(&ewaldRtolIsSet_)
                               .description("New value for ewald-rtol"));
    options->addOption(RealOption("fs")
                               .store(&fourierSpacing_)
                               .storeIsSet(&fourierSpacingIsSet_)
                               .description("New value for fourierspacing (nm); recomputes the FFT grid"));
    options->addOption(
            RealOption("rcoul").store(&rcoulomb_).storeIsSet(&rcoulombIsSet_).description("New value for rcoulomb (nm)"));
}

int AdjustEstat::run()
{
    if (!pmeOrderIsSet_ && !ewaldRtolIsSet_ && !fourierSpacingIsSet_ && !rcoulombIsSet_)
    {
        GMX_THROW(InvalidInputError("Nothing to do: pass at least one of -order, -rtol, -fs, -rcoul"));
    }

    t_inputrec  irInstance;
    t_inputrec* ir = &irInstance;
    gmx_mtop_t  mtop;
    t_state     state;
    read_tpx_state(inputTprFileName_, ir, &state, &mtop);

    if (ir->coulombtype != CoulombInteractionType::Pme)
    {
        GMX_THROW(InvalidInputError("The input tpr does not use PME electrostatics"));
    }

    if (pmeOrderIsSet_)
    {
        fprintf(stderr, "pme-order:      %d -> %d\n", ir->pme_order, pmeOrder_);
        ir->pme_order = pmeOrder_;
    }
    if (ewaldRtolIsSet_)
    {
        fprintf(stderr, "ewald-rtol:     %g -> %g\n", ir->ewald_rtol, ewaldRtol_);
        ir->ewald_rtol = ewaldRtol_;
    }
    if (rcoulombIsSet_)
    {
        fprintf(stderr, "rcoulomb:       %g -> %g nm\n", ir->rcoulomb, rcoulomb_);
        ir->rcoulomb = rcoulomb_;
        /* With PME, the short-range kernels require rcoulomb >= rvdw */
        if (ir->rvdw > ir->rcoulomb)
        {
            fprintf(stderr,
                    "WARNING: rvdw (%g nm) > new rcoulomb; lowering rvdw to %g nm as well\n",
                    ir->rvdw,
                    ir->rcoulomb);
            ir->rvdw = ir->rcoulomb;
        }
        /* Without Verlet buffer tuning, rlist is fixed by the tpr and must
         * cover the cut-offs */
        if (ir->verletbuf_tol <= 0)
        {
            const real minRlist = std::max(ir->rcoulomb, ir->rvdw);
            if (ir->rlist < minRlist)
            {
                fprintf(stderr,
                        "WARNING: rlist (%g nm) < new cut-offs; raising rlist to %g nm\n",
                        ir->rlist,
                        minRlist);
                ir->rlist = minRlist;
            }
        }
    }
    if (fourierSpacingIsSet_)
    {
        int nkx = 0, nky = 0, nkz = 0;
        calcFftGrid(nullptr,
                    state.box,
                    fourierSpacing_,
                    minimalPmeGridSize(ir->pme_order),
                    &nkx,
                    &nky,
                    &nkz);
        fprintf(stderr,
                "fourierspacing: %g -> %g nm, FFT grid: %d x %d x %d -> %d x %d x %d\n",
                ir->fourier_spacing,
                fourierSpacing_,
                ir->nkx,
                ir->nky,
                ir->nkz,
                nkx,
                nky,
                nkz);
        ir->fourier_spacing = fourierSpacing_;
        ir->nkx             = nkx;
        ir->nky             = nky;
        ir->nkz             = nkz;
    }

    write_tpx_state(outputTprFileName_.c_str(), ir, &state, mtop);

    return 0;
}

} // namespace

LIBGROMACS_EXPORT const char AdjustEstatInfo::name[]             = "adjust-estat";
LIBGROMACS_EXPORT const char AdjustEstatInfo::shortDescription[] = "Patch electrostatics settings in a run input file";
ICommandLineOptionsModulePointer AdjustEstatInfo::create()
{
    return ICommandLineOptionsModulePointer(std::make_unique<AdjustEstat>());
}

} // namespace gmx
