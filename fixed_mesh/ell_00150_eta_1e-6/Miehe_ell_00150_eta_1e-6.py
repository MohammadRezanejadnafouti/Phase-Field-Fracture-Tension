# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# PhD student, Dept. of Civil Engineering                              #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
# Single edge notched tension test                                     #
# Using phase field method without phasefieldx library                 #
# Miehe et al. doi:10.1016/j.cma.2010.04.011                           #
# -------------------------------------------------------------------- #

import os
import meshio
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh, io
from dolfinx.io import XDMFFile
from dolfinx.fem import petsc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

comm = MPI.COMM_WORLD
rank = comm.rank
output = "Miehe_ell_00150_eta_1e-6"
if rank == 0:
    os.makedirs(output, exist_ok=True)
comm.barrier()

start = time.perf_counter() 

# Parameters

lmbda = 121.15          # kN/mm^2
mu = 80.77              # kN/mm^2
Gc = 2.7e-3             # kN/mm
k_residual = 1.0e-8
eta_viscosity = 1.0e-6  # later: 0.0 for rate-independent case
ell = 0.0150            # later: 0.0075
tau = 1.0

# Loading

load_step = 2000
delta_u_large = 1.0e-5
delta_u_small = 1.0e-6
def load_increment(step):
    if step <= 500:
        return delta_u_large
    return delta_u_small

# Mesh

def build_dolfinx_mesh_from_msh(mesh_file):
    if rank == 0: # MPI
        msh = meshio.read(mesh_file)

        if "quad" in msh.cells_dict:
            cell_type = "quad"
        elif "triangle" in msh.cells_dict:
            cell_type = "triangle"
        else:
            raise ValueError("No quad or triangle cells found in mesh.")

        cells_2d = msh.cells_dict[cell_type]
        domain_data = msh.cell_data_dict["gmsh:physical"][cell_type]

        meshio.write(
            "model_problem_2_mesh.xdmf",
            meshio.Mesh(
                points=msh.points[:, :2],
                cells=[(cell_type, cells_2d)],
                cell_data={"name_to_read": [domain_data]},
            ),
        )

        if "line" not in msh.cells_dict:
            raise ValueError("No line cells found for boundary facet tags.")

        facet_cells = msh.cells_dict["line"]
        facet_data = msh.cell_data_dict["gmsh:physical"]["line"]

        meshio.write(
            "model_problem_2_facets.xdmf",
            meshio.Mesh(
                points=msh.points[:, :2],
                cells=[("line", facet_cells)],
                cell_data={"name_to_read": [facet_data]},
            ),
        )
    comm.barrier() # MPI
    with XDMFFile(comm, "model_problem_2_mesh.xdmf", "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")
        cell_tags = xdmf.read_meshtags(domain, name="Grid")

    domain.topology.create_connectivity(
        domain.topology.dim - 1,
        domain.topology.dim,
    )

    with XDMFFile(comm, "model_problem_2_facets.xdmf", "r") as xdmf:
        facet_tags = xdmf.read_meshtags(domain, name="Grid")

    return domain, cell_tags, facet_tags
mesh_file = "mesh.msh"
domain, cell_tags, facet_tags = build_dolfinx_mesh_from_msh(mesh_file)
tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)
bottom_tag = 9
top_tag = 10
surface_tag = 8

# Function spaces

V_u = fem.functionspace(domain, ("Lagrange", 1, (2,)))
V_d = fem.functionspace(domain, ("Lagrange", 1))
V_H = fem.functionspace(domain, ("DG", 0))

u = fem.Function(V_u, name="u")
u_old = fem.Function(V_u, name="u_old")
u_trial = ufl.TrialFunction(V_u)
u_test = ufl.TestFunction(V_u)

d = fem.Function(V_d, name="d")
d_old = fem.Function(V_d, name="d_old")
d_trial = ufl.TrialFunction(V_d)
d_test = ufl.TestFunction(V_d)

H = fem.Function(V_H, name="H")
H_old = fem.Function(V_H, name="H_old")

u.x.array[:] = 0.0
u_old.x.array[:] = 0.0

d.x.array[:] = 0.0
d_old.x.array[:] = 0.0

H.x.array[:] = 0.0
H_old.x.array[:] = 0.0

# Material constants

lmbda_c = fem.Constant(domain, PETSc.ScalarType(lmbda))
mu_c = fem.Constant(domain, PETSc.ScalarType(mu))
Gc_c = fem.Constant(domain, PETSc.ScalarType(Gc))
ell_c = fem.Constant(domain, PETSc.ScalarType(ell))
k_residual_c = fem.Constant(domain, PETSc.ScalarType(k_residual))
eta_viscosity_c = fem.Constant(domain, PETSc.ScalarType(eta_viscosity))
tau_c = fem.Constant(domain, PETSc.ScalarType(tau))

body_force_c = fem.Constant(domain, np.array((0.0, 0.0), dtype=PETSc.ScalarType),)

# Strain and energy split

def eps(u):
    return ufl.sym(ufl.grad(u))

def positive(x):
    return ufl.max_value(x, 0.0)

def negative(x):
    return ufl.min_value(x, 0.0)

def psi_plus(u):
    e = eps(u)
    tr_e = ufl.tr(e)
    e00 = e[0, 0]
    e01 = e[0, 1]
    e11 = e[1, 1]
    center = 0.5 * (e00 + e11)
    radius = ufl.sqrt(0.25 * (e00 - e11) ** 2 + e01 ** 2 + 1.0e-16)
    e1 = center + radius
    e2 = center - radius
    return (0.5 * lmbda_c * positive(tr_e) ** 2+ mu_c * (positive(e1) ** 2 + positive(e2) ** 2))

def psi_minus(u):
    e = eps(u)
    tr_e = ufl.tr(e)
    e00 = e[0, 0]
    e01 = e[0, 1]
    e11 = e[1, 1]
    center = 0.5 * (e00 + e11)
    radius = ufl.sqrt(0.25 * (e00 - e11) ** 2 + e01 ** 2 + 1.0e-16)
    e1 = center + radius
    e2 = center - radius
    return (0.5 * lmbda_c * negative(tr_e) ** 2 + mu_c * (negative(e1) ** 2 + negative(e2) ** 2))

def degradation(d):
    return (1.0 - d) ** 2 + k_residual_c

def psi_elastic(u, d):
    return degradation(d) * psi_plus(u) + psi_minus(u)

dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)

# Boundary conditions

u_top_value = fem.Constant(domain, PETSc.ScalarType(0.0))
zero = fem.Constant(domain, PETSc.ScalarType(0.0))

top_facets = facet_tags.find(top_tag)
top_y_dofs = fem.locate_dofs_topological(V_u.sub(1), fdim, top_facets)
bc_top_y = fem.dirichletbc(u_top_value, top_y_dofs, V_u.sub(1))

bottom_facets = facet_tags.find(bottom_tag)
bottom_y_dofs = fem.locate_dofs_topological(V_u.sub(1), fdim, bottom_facets)
bc_bottom_y = fem.dirichletbc(zero, bottom_y_dofs, V_u.sub(1))


def bottom_left_point(x):
    return np.logical_and(np.isclose(x[0], -0.5), np.isclose(x[1], -0.5))


bottom_left_vertices = mesh.locate_entities_boundary(domain, 0, bottom_left_point)
fix_x_dofs = fem.locate_dofs_topological(V_u.sub(0), 0, bottom_left_vertices)
bc_fix_x = fem.dirichletbc(zero, fix_x_dofs, V_u.sub(0))


top_x_dofs = fem.locate_dofs_topological(V_u.sub(0),fdim,top_facets)
bc_top_x = fem.dirichletbc(zero,top_x_dofs,V_u.sub(0))

bcs_u = [bc_bottom_y, bc_top_y, bc_fix_x,bc_top_x]

# History field 

H_trial = ufl.TrialFunction(V_H)
H_test = ufl.TestFunction(V_H)

H_expr = ufl.max_value(H_old, psi_plus(u_old))

a_H = H_test * H_trial  * dx
L_H = H_test * H_expr * dx

problem_H = petsc.LinearProblem(
    a_H,
    L_H,
    bcs=[],
    u=H,
    petsc_options_prefix="history",
    petsc_options={"ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps"}) # MPI


# Phase-field problem

a_d = (Gc_c * (d_test * d_trial / ell_c + ell_c * ufl.inner(ufl.grad(d_test), ufl.grad(d_trial)))
    + eta_viscosity_c / tau_c * d_test * d_trial
    + 2.0 * H * d_test * d_trial) * dx

L_d = (d_test * (eta_viscosity_c / tau_c) * d_old + 2.0 * d_test * H) * dx

problem_d = petsc.LinearProblem(
    a_d,
    L_d,
    bcs=[],
    u=d,
    petsc_options_prefix="phasefield",
    petsc_options={"ksp_type": "preonly",
        "pc_type": "lu",
         "pc_factor_mat_solver_type": "mumps",}) # MPI

# Displacement problem

Pi_u = psi_elastic(u, d) * dx - ufl.inner(body_force_c, u) * dx
R_u = ufl.derivative(Pi_u, u, u_test)
J_u = ufl.derivative(R_u, u, u_trial)
reaction_form = fem.form(R_u)

petsc_options_u = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_max_it": 100,
    "snes_rtol": 1.0e-8,
    "snes_atol": 1.0e-9,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps"}

problem_u = petsc.NonlinearProblem(
    R_u,
    u,
    bcs=bcs_u,
    J=J_u,
    petsc_options=petsc_options_u,
    petsc_options_prefix="elasticity")

# Output 

output_every = 50

xdmf_u = io.XDMFFile(comm, os.path.join(output, "u.xdmf"), "w")
xdmf_d = io.XDMFFile(comm, os.path.join(output, "d.xdmf"), "w")
xdmf_H = io.XDMFFile(comm, os.path.join(output, "H.xdmf"), "w")

xdmf_u.write_mesh(domain)
xdmf_d.write_mesh(domain)
xdmf_H.write_mesh(domain)


def load_calculator(top_y_dofs):
    reaction_vec = petsc.assemble_vector(reaction_form)
    reaction_vec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,mode=PETSc.ScatterMode.REVERSE) # MPI
    reaction_vec.assemble()
    reaction_array = reaction_vec.array
    
    local_size = reaction_array.shape[0] # MPI ابتدا فقط DOFهایی را نگه می‌داریم که داخل بردار محلی همان rank قرار دارند
    local_top_y_dofs = top_y_dofs[top_y_dofs < local_size] # MPI ابتدا فقط DOFهایی را نگه می‌داریم که داخل بردار محلی همان rank قرار دارند
    local_load_top = np.sum(reaction_array[local_top_y_dofs]) # MPI سپس فقط سهم همان DOFهای محلی را جمع می‌کنیم
    
    reaction_vec.destroy()
    total_load_top = comm.allreduce(local_load_top,op=MPI.SUM,) # MPI در پایان نیز سهم تمام rankها را با یکدیگر جمع می‌کنیم
    return np.abs(total_load_top)
    

displacement = []
load = []
current_u = 0.0

# Load loop

for step in range(1, load_step + 1):
    step_time_start = time.perf_counter()

    du = load_increment(step)
    current_u += du
    u_top_value.value = PETSc.ScalarType(current_u)

    # eta remains equal to 1e-6
    tau_c.value = PETSc.ScalarType(du)
    viscosity_coeff = eta_viscosity / du

    # 1. History from previous displacement
    problem_H.solve()
    H.x.scatter_forward()

    # 2. Phase field
    problem_d.solve()
    d.x.scatter_forward()

    # 3. Mechanical displacement
    problem_u.solve()
    u.x.scatter_forward()

    load_value = load_calculator(top_y_dofs)
    load.append(load_value)
    displacement.append(current_u)
    
    step_time = time.perf_counter() - step_time_start

    if step % output_every == 0 or step == 1:
        xdmf_u.write_function(u, current_u)
        xdmf_d.write_function(d, current_u)
        xdmf_H.write_function(H, current_u)

        max_d_local = np.max(d.x.array)
        max_H_local = np.max(H.x.array)

        max_d = comm.allreduce(max_d_local, op=MPI.MAX)
        max_H = comm.allreduce(max_H_local, op=MPI.MAX)

        if rank == 0:
            print(
                f"step = {step:5d}, "
                f"u_top = {current_u:.6e}, "
                f"load = {load_value:.6e}, "
                f"max(d) = {max_d:.6e}, "
                f"max(H) = {max_H:.6e}, "
                f"eta/tau = {viscosity_coeff:.6e}, "
                f"step_time = {step_time:.2f} s",
                flush=True,
            )
    # Store current solution for the next load step
    H_old.x.array[:] = H.x.array
    d_old.x.array[:] = d.x.array
    u_old.x.array[:] = u.x.array

    H_old.x.scatter_forward()
    d_old.x.scatter_forward()
    u_old.x.scatter_forward()

xdmf_u.close()
xdmf_d.close()
xdmf_H.close()


if rank == 0 :
    data = np.column_stack((displacement, load))
    np.savetxt(os.path.join(output, "load_displacement.csv"),
        data,
        delimiter=",",
        header="displacement_mm,load_kN",
        comments="")
    plt.figure(figsize=(6,4))
    plt.plot(displacement, load, linewidth=2)
    plt.xlabel("Displacement [mm]")
    plt.ylabel("Load [kN]")
    plt.savefig(os.path.join(output, "load_displacement.png"),
        dpi=300,
        bbox_inches="tight")
    plt.close()
    
comm.barrier()
end = time.perf_counter()
simulation_time = end - start
if rank == 0:
    print(f'For phase field length scale {ell}', flush=True)
    print('and', flush=True)
    print(f'Viscosity {eta_viscosity}', flush=True)
    print("Simulation finished.", flush=True)
    print(f"Simulation took long = {simulation_time:.2f} seconds", flush=True)
    print(f"Simulation took long = {simulation_time/60.0:.2f} minutes", flush=True)