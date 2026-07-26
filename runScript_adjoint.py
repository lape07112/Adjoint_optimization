import os
import argparse
import numpy as np
from mpi4py import MPI
import openmdao.api as om
from mphys.multipoint import Multipoint
from dafoam.mphys import DAFoamBuilder, OptFuncs
from mphys.scenario_aerodynamic import ScenarioAerodynamic
from pygeo.mphys import OM_DVGEOCOMP

parser = argparse.ArgumentParser()
parser.add_argument("-optimizer", type=str, default="IPOPT")
parser.add_argument("-task",      type=str, default="run_driver")
args = parser.parse_args()


def generate_cylinder_ffd(fname, nx=5, ny=5, nz=2):
    xs = np.linspace(-0.6, 0.6, nx)
    ys = np.linspace(-0.6, 0.6, ny)
    zs = np.array([0.0, 0.1])
    pts = np.zeros((nx, ny, nz, 3))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                pts[i,j,k] = [xs[i], ys[j], zs[k]]
    with open(fname, "w") as f:
        f.write("1\n")
        f.write(f"{nx} {ny} {nz}\n")
        for coord in range(3):
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        f.write(f"{pts[i,j,k,coord]:f} ")
            f.write("\n")
    print(f"[FFD] Создан файл {fname}  ({nx}×{ny}×{nz}), бокс ±0.6м")

ffd_file = "FFD/cylinderFFD.xyz"
os.makedirs("FFD", exist_ok=True)
generate_cylinder_ffd(ffd_file)


U0       = 10.0
p0       = 0.0
nuTilda0 = 0.03
A0       = 0.1
rho0     = 1.0

daOptions = {
    "designSurfaces": ["wing"],
    "solverName":     "DASimpleFoam",
    "primalMinResTol": 1.0e-3,
    "primalBC": {
        "U0":       {"variable": "U",       "patches": ["inout"], "value": [U0, 0.0, 0.0]},
        "p0":       {"variable": "p",       "patches": ["inout"], "value": [p0]},
        "nuTilda0": {"variable": "nuTilda", "patches": ["inout"], "value": [nuTilda0]},
        "useWallFunction": True,
    },
    # "objFunc" — читается в mphys_add_funcs() для регистрации CD/CL как выходов OpenMDAO
    "objFunc": {
        "CD": {
            "part1": {
                "type":          "force",
                "source":        "patchToFace",
                "patches":       ["wing"],
                "directionMode": "fixedDirection",
                "direction":     [1.0, 0.0, 0.0],
                "scale":         1.0 / (0.5 * U0 * U0 * A0 * rho0),
                "addToAdjoint":  True,
            }
        },
        "CL": {
            "part1": {
                "type":          "force",
                "source":        "patchToFace",
                "patches":       ["wing"],
                "directionMode": "fixedDirection",
                "direction":     [0.0, 1.0, 0.0],
                "scale":         1.0 / (0.5 * U0 * U0 * A0 * rho0),
                "addToAdjoint":  False,
            }
        },
    },
    "designVar": {
        "shapex": {"designVarType": "FFD"},
        "shapey": {"designVarType": "FFD"},
    },
    "adjEqnOption": {
        "gmresRelTol":      1.0e-6,
        "pcFillLevel":      1,
        "jacMatReOrdering": "rcm",
    },
    "normalizeStates": {
        "U":       U0,
        "p":       U0 * U0 / 2.0,
        "nuTilda": nuTilda0 * 10.0,
        "phi":     1.0,
    },
}

meshOptions = {
    "gridFile": os.getcwd(),
    "fileType": "OpenFOAM",
    "symmetryPlanes": [
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 0.0, 0.1], [0.0, 0.0, 1.0]],
    ],
}


class Top(Multipoint):
    def setup(self):
        dafoam_builder = DAFoamBuilder(daOptions, meshOptions, scenario="aerodynamic")
        dafoam_builder.initialize(self.comm)

        self.add_subsystem("dvs",      om.IndepVarComp(), promotes=["*"])
        self.add_subsystem("mesh",     dafoam_builder.get_mesh_coordinate_subsystem())
        self.add_subsystem("geometry", OM_DVGEOCOMP(file=ffd_file, type="ffd"))
        self.mphys_add_scenario("scenario1", ScenarioAerodynamic(aero_builder=dafoam_builder))

        self.connect("mesh.x_aero0",    "geometry.x_aero_in")
        self.connect("geometry.x_aero0", "scenario1.x_aero")

    def configure(self):
        points = self.mesh.mphys_get_surface_mesh()
        self.geometry.nom_add_discipline_coords("aero", points)

        self.scenario1.aero_post.functionals.mphys_add_funcs()

        nShapeX = self.geometry.nom_addLocalDV(dvName="shapex", axis="x")
        nShapeY = self.geometry.nom_addLocalDV(dvName="shapey", axis="y")

        self.dvs.add_output("shapex", val=np.zeros(nShapeX))
        self.dvs.add_output("shapey", val=np.zeros(nShapeY))
        self.connect("shapex", "geometry.shapex")
        self.connect("shapey", "geometry.shapey")

        self.add_design_var("shapex", lower=-0.15, upper=0.15, scaler=1.0)
        self.add_design_var("shapey", lower=-0.15, upper=0.15, scaler=1.0)

        self.add_objective("scenario1.aero_post.CD", scaler=1.0)


prob = om.Problem()
prob.model = Top()
prob.setup(mode="rev")
om.n2(prob, show_browser=False, outfile="mphys_n2.html")

# Оптимизатор

prob.driver = om.pyOptSparseDriver()
prob.driver.options["optimizer"] = args.optimizer

if args.optimizer == "IPOPT":
    prob.driver.opt_settings = {
        "tol":             1.0e-5,
        "constr_viol_tol": 1.0e-5,
        "max_iter":        50,
        "print_level":     5,
        "output_file":     "opt_IPOPT.txt",
        "mu_strategy":     "adaptive",
        "limited_memory_max_history": 10,
        "nlp_scaling_method": "none",
        "alpha_for_y":     "full",
        "recalc_y":        "yes",
    }
elif args.optimizer == "SLSQP":
    prob.driver.opt_settings = {"ACC": 1.0e-5, "MAXIT": 50, "IFILE": "opt_SLSQP.txt"}
elif args.optimizer == "SNOPT":
    prob.driver.opt_settings = {
        "Major feasibility tolerance": 1.0e-5,
        "Major optimality tolerance":  1.0e-5,
        "Verify level": -1,
        "Major iterations limit": 50,
        "Print file":   "opt_SNOPT_print.txt",
        "Summary file": "opt_SNOPT_summary.txt",
    }

prob.driver.options["debug_print"]    = ["nl_cons", "objs", "desvars"]
prob.driver.options["print_opt_prob"] = True
prob.driver.hist_file = "OptView.hst"

# Запуск

optFuncs = OptFuncs(daOptions, prob)

if args.task == "run_driver":
    prob.run_driver()

elif args.task == "run_model":
    prob.run_model()
    if MPI.COMM_WORLD.rank == 0:
        print(f"\n{'='*50}")
        try:
            CD = prob.get_val("scenario1.aero_post.CD")[0]
            CL = prob.get_val("scenario1.aero_post.CL")[0]
            print(f"CD = {CD:.6f}")
            print(f"CL = {CL:.6f}")
        except Exception as e:
            print(f"[!] {e}")
        print(f"{'='*50}\n")

elif args.task == "check_totals":
    prob.run_model()
    prob.check_totals(
        of=["scenario1.aero_post.CD"],
        wrt=["shapex", "shapey"],
        compact_print=True, step=1e-3,
        form="central", step_calc="abs"
    )

else:
    print("task arg not valid!")
