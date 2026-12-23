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
import gc

comm = MPI.COMM_WORLD
rank = comm.rank
output = "Miehe_ell_00075_eta_1e-6"
if rank == 0:
    os.makedirs(output, exist_ok=True)
comm.barrier()

start = time.perf_counter() 

# Parameters

lmbda = 121.15          # kN/mm^2
mu = 80.77              # kN/mm^2
Gc = 2.7e-3             # kN/mm
k_residual = 1.0e-8
eta_viscosity = 1.0e-6  # later: 0 for rate-independent case
ell = 0.0075           # later: 0.0075
tau = 1.0

# Loading

load_step = 1800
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

        if "triangle" not in msh.cells_dict:
            raise ValueError(
        "Adaptive refinement requires a triangular mesh, "
        "but no triangle cells were found.")

        cell_type = "triangle"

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
body_force_c = fem.Constant(domain, np.array((0.0, 0.0), dtype=PETSc.ScalarType))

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


# The model has only one material region. The cell and facet tags are needed
# only to build the initial boundary conditions. Using untagged measures makes
# the variational forms independent of MeshTag transfer after refinement.
dx = ufl.Measure("dx", domain=domain)
ds = ufl.Measure("ds", domain=domain)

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

# - - - - - - - - - - - - - - - - - - - - - - - -  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
#                                    vvvvvv    # For Adaptive Mesh Option #    vvvvvv
# - - - - - - - - - - - - - - - - - - - - - - - -  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

# Adaptive mesh parameters

adaptive_mesh = True
adaptive_alpha_history = 0.50
adaptive_damage_threshold = 0.50
adaptive_damage_upper = 0.95
adaptive_energy = 0.80
adaptive_target_h = 0.0025

# functions for adaptive option

# Convert an expression to a cell value DG0
def create_DG0(expression , msh , name):
    V0 = fem.functionspace(msh, ('DG' , 0))
    result = fem.Function(V0 , name=name)
    expression_DG0 = fem.Expression(
        expression,
        V0.element.interpolation_points,
    )
    result.interpolate(expression_DG0)
    result.x.scatter_forward()
    return result

# Cell number for refinement
def mark_cells_for_refinement(msh, u, d, H, H_old):
    tdim = msh.topology.dim
    number_local_cells = msh.topology.index_map(tdim).size_local
    local_cells = np.arange(number_local_cells, dtype=np.int32)
    
    history_increment = np.maximum(np.real(H.x.array[:number_local_cells])-np.real(H_old.x.array[:number_local_cells]),0.0)
    # the largest historical increase over the current rank
    if history_increment.size > 0:
        local_max_history_increment = float(np.max(history_increment))
    else:
        local_max_history_increment = 0
        
    d_cell = create_DG0(d , msh , 'damage') # Converts the nodal damage field to an average value per cell
    damage_cell_local = np.real(d_cell.x.array[:number_local_cells])  # Extracts the damage value of cells belonging to the current rank
    
    energy_cell = create_DG0(psi_plus(u) , msh , 'positive_energy')
    energy_cell_local = np.real(energy_cell.x.array[:number_local_cells])
    # The maximum positive energy on the current MPI rank
    if energy_cell_local.size > 0:
        local_max_energy = float(np.max(energy_cell_local))
    else:
        local_max_energy = 0 
        
    global_max_history_increment = msh.comm.allreduce(local_max_history_increment, op=MPI.MAX) # finds the maximum history value across all MPI ranks in the entire domain
    global_max_energy = msh.comm.allreduce(local_max_energy, op=MPI.MAX) # finds the maximum energy value across all MPI ranks in the entire domain
    
    history_marker = np.zeros(number_local_cells, dtype=bool)
    energy_marker = np.zeros(number_local_cells, dtype=bool)
    
    if global_max_history_increment > 0:
        history_marker = (history_increment > adaptive_alpha_history * global_max_history_increment)
    
    if global_max_energy > 0:
        energy_marker = (energy_cell_local > adaptive_energy * global_max_energy)
    
    # Refine the active fracture process zone, but do not keep refining the
    # fully broken crack wake where d is already close to one.
    active_damage_zone = damage_cell_local < adaptive_damage_upper
    damage_marker = (
        (damage_cell_local > adaptive_damage_threshold)
        & active_damage_zone
    )
    
    marker = (
        ((history_marker & energy_marker) | damage_marker)
        & active_damage_zone
    )
    
    cell_size = msh.h(tdim, local_cells) # Calculates the geometric size of each cell
    
    size_condition = cell_size > adaptive_target_h * (1.0 + 1.0e-12)
    marker = marker & size_condition
    
    return local_cells[marker]

def refine_marked_cells(msh, marked_cells):
    tdim = msh.topology.dim
    edge_dim = 1
    msh.topology.create_entities(edge_dim ) # Create and number all local edges of the mesh
    msh.topology.create_connectivity(tdim, edge_dim)
    marked_cells = np.array(marked_cells, dtype=np.int32) # Converts the output of the markup function to a NumPy array of 32-bit integer type
    marked_edges = mesh.compute_incident_entities(msh.topology, marked_cells, tdim, edge_dim) # Finds all edges connected to the marked cells
    marked_edges = np.unique(marked_edges).astype(np.int32) # Remove duplicate edges
    # Keep the default identity partitioner. It preserves the MPI ownership of
    # parent cells and updates the ghost layer. MeshTags are intentionally not
    # transferred; the simple geometric boundaries are rebuilt below.
    new_msh, _, _ = mesh.refine(msh, marked_edges)
    return new_msh
    
def create_new_functionspaces(new_msh):
    new_V_u = fem.functionspace(new_msh, ("Lagrange", 1, (2,)))
    new_V_d = fem.functionspace(new_msh, ("Lagrange", 1))
    new_V_H = fem.functionspace(new_msh, ("DG", 0))
    return new_V_u, new_V_d, new_V_H  
        
def transfer_new_and_old_fields_to_new_mesh(current_field, old_field, new_functionspace): # u , u_old  or  d , d_old  or  H , H_old
    new_current_field = fem.Function(new_functionspace, name=current_field.name)
    new_old_field = fem.Function(new_functionspace, name=old_field.name)
    new_msh = new_functionspace.mesh
    tdim = new_msh.topology.dim
    new_cell_map = new_msh.topology.index_map(tdim) # Keeps owned and ghost cell information at the current rank
    number_new_cells = (new_cell_map.size_local + new_cell_map.num_ghosts) # Total number of cells on the rank
    new_cells = np.arange(number_new_cells, dtype=np.int32) # Creating destination cell numbers
    interpolation_data = fem.create_interpolation_data(new_functionspace, current_field.function_space,new_cells,padding=1.0e-12) # way
    new_current_field.interpolate_nonmatching(current_field,new_cells,interpolation_data=interpolation_data) # transfer
    new_old_field.interpolate_nonmatching(old_field, new_cells, interpolation_data=interpolation_data) # transfer
    new_current_field.x.scatter_forward()
    new_old_field.x.scatter_forward()
    return new_current_field, new_old_field

def create_new_constants(new_msh, du):
    new_lmbda_c = fem.Constant(new_msh, PETSc.ScalarType(lmbda))
    new_mu_c = fem.Constant(new_msh, PETSc.ScalarType(mu))
    new_Gc_c = fem.Constant(new_msh, PETSc.ScalarType(Gc))
    new_ell_c = fem.Constant(new_msh, PETSc.ScalarType(ell))
    new_k_residual_c = fem.Constant(new_msh, PETSc.ScalarType(k_residual))
    new_eta_viscosity_c = fem.Constant(new_msh, PETSc.ScalarType(eta_viscosity))
    new_tau_c = fem.Constant(new_msh,PETSc.ScalarType(du))
    new_body_force_c = fem.Constant(new_msh, np.array((0.0, 0.0),dtype=PETSc.ScalarType))
    return (new_lmbda_c, new_mu_c, new_Gc_c, new_ell_c, new_k_residual_c, new_eta_viscosity_c, new_tau_c, new_body_force_c)
    
def create_new_boundary_conditions(new_msh, new_V_u, current_u):
    new_tdim = new_msh.topology.dim
    new_fdim = new_tdim - 1
    
    new_msh.topology.create_entities(new_fdim)
    new_msh.topology.create_connectivity(new_fdim, new_tdim)

    new_u_top_value = fem.Constant(new_msh, PETSc.ScalarType(current_u))

    new_zero = fem.Constant(new_msh, PETSc.ScalarType(0.0))

    # Rebuild boundary entities directly from geometry. This is MPI-safe and
    # avoids dolfinx.mesh.transfer_meshtag on a ghosted refined mesh.
    new_top_facets = mesh.locate_entities_boundary(
        new_msh,
        new_fdim,
        lambda x: np.isclose(x[1], 0.5),
    )

    new_bottom_facets = mesh.locate_entities_boundary(
        new_msh,
        new_fdim,
        lambda x: np.isclose(x[1], -0.5),
    )

    # Entire top boundary: uy = current_u
    new_top_y_dofs = fem.locate_dofs_topological(new_V_u.sub(1), new_fdim, new_top_facets)
    new_bc_top_y = fem.dirichletbc(new_u_top_value, new_top_y_dofs, new_V_u.sub(1))

    # Entire bottom boundary: uy = 0
    new_bottom_y_dofs = fem.locate_dofs_topological(new_V_u.sub(1), new_fdim, new_bottom_facets)
    new_bc_bottom_y = fem.dirichletbc(new_zero, new_bottom_y_dofs, new_V_u.sub(1))

    # Bottom-left corner: ux = 0
    new_bottom_left_vertices = mesh.locate_entities_boundary(new_msh, 0, bottom_left_point)
    new_fix_x_dofs = fem.locate_dofs_topological(new_V_u.sub(0), 0, new_bottom_left_vertices)
    new_bc_fix_x = fem.dirichletbc(new_zero, new_fix_x_dofs, new_V_u.sub(0))

    # Entire top boundary: ux = 0
    new_top_x_dofs = fem.locate_dofs_topological(new_V_u.sub(0), new_fdim, new_top_facets)
    new_bc_top_x = fem.dirichletbc(new_zero, new_top_x_dofs, new_V_u.sub(0))
    new_bcs_u = [new_bc_bottom_y, new_bc_top_y, new_bc_fix_x, new_bc_top_x]
    
    return (new_u_top_value, new_zero, new_top_y_dofs, new_bcs_u)
    
def create_new_problems(new_msh, new_V_u, new_V_d, new_V_H, new_u, new_u_old, new_d, new_d_old, new_H, new_H_old, new_bcs_u, mesh_version):
    new_dx = ufl.Measure("dx", domain=new_msh)
    new_ds = ufl.Measure("ds", domain=new_msh)

    # History problem

    new_H_trial = ufl.TrialFunction(new_V_H)
    new_H_test = ufl.TestFunction(new_V_H)

    new_H_expr = ufl.max_value(new_H_old, psi_plus(new_u_old))
    
    new_a_H = (new_H_test * new_H_trial * new_dx)

    new_L_H = (new_H_test * new_H_expr * new_dx)

    new_problem_H = petsc.LinearProblem(
        new_a_H,
        new_L_H,
        bcs=[],
        u=new_H,
        petsc_options_prefix=(f"history_mesh_{mesh_version}"),
        petsc_options={"ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps"})

    # Phase-field problem

    new_d_trial = ufl.TrialFunction(new_V_d)
    new_d_test = ufl.TestFunction(new_V_d)

    new_a_d = (Gc_c* (new_d_test * new_d_trial/ ell_c + ell_c * ufl.inner( ufl.grad(new_d_test), ufl.grad(new_d_trial)))
        + eta_viscosity_c / tau_c * new_d_test * new_d_trial
         + 2.0 * new_H * new_d_test * new_d_trial) * new_dx

    new_L_d = (new_d_test * ( eta_viscosity_c / tau_c) * new_d_old + 2.0 * new_d_test * new_H) * new_dx

    new_problem_d = petsc.LinearProblem(
        new_a_d,
        new_L_d,
        bcs=[],
        u=new_d,
        petsc_options_prefix=(f"phasefield_mesh_{mesh_version}"),
        petsc_options={"ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps"})

    # Displacement problem

    new_u_trial = ufl.TrialFunction(new_V_u)
    new_u_test = ufl.TestFunction(new_V_u)

    new_Pi_u = (psi_elastic(new_u, new_d,) * new_dx - ufl.inner( body_force_c, new_u) * new_dx)
    new_R_u = ufl.derivative( new_Pi_u, new_u, new_u_test)
    new_J_u = ufl.derivative(new_R_u, new_u, new_u_trial)

    new_reaction_form = fem.form(new_R_u)

    new_problem_u = petsc.NonlinearProblem(
        new_R_u,
        new_u,
        bcs=new_bcs_u,
        J=new_J_u,
        petsc_options=petsc_options_u,
        petsc_options_prefix=(f"elasticity_mesh_{mesh_version}"))

    return (new_dx, new_ds, new_problem_H, new_problem_d, new_problem_u, new_reaction_form)

mesh_version = 0

# - - - - - - - - - - - - - - - - - - - - - - - -  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
#                                    ^^^^^^    # For Adaptive Mesh Option #    ^^^^^^
# - - - - - - - - - - - - - - - - - - - - - - - -  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

# Output 

output_every = 50

displacement = []
load = []
current_u = 0.0

# One ParaView time series. Because adaptive refinement changes the topology,
# the current mesh is written with a unique name at every output step.
xdmf_d = io.XDMFFile(
    comm,
    os.path.join(output, "d.xdmf"),
    "w",
)

# Load loop

for step in range(1, load_step + 1):
    step_time_start = time.perf_counter()

    du = load_increment(step)
    current_u += du
    u_top_value.value = PETSc.ScalarType(current_u)

    # eta remains equal to 1e-6
    tau_c.value = PETSc.ScalarType(du)
    viscosity_coeff = eta_viscosity / du
    
    refinement_cycles_this_step = 0

    while True:
        # 1. History from previous displacement
        problem_H.solve()
        H.x.scatter_forward()

        # 2. Phase field
        problem_d.solve()
        d.x.scatter_forward()

        # 3. Mechanical displacement
        problem_u.solve()
        u.x.scatter_forward()
# - - - - - - - - - - - - - - - - - - - - - - - -  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
#                                    vvvvvv    # For Adaptive Mesh Option #    vvvvvv
# - - - - - - - - - - - - - - - - - - - - - - - -  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
        if not adaptive_mesh:
            break

        # Check refinement at every load step. Keep refining and resolving
        # within this same load step until no eligible marked cell larger
        # than adaptive_target_h remains.
        marked_cells = mark_cells_for_refinement(domain, u, d, H, H_old)
        
        number_marked_local = marked_cells.size
        number_marked_global = comm.allreduce(number_marked_local, op=MPI.SUM)
        if number_marked_global == 0:
            break
       
        new_msh = refine_marked_cells(domain, marked_cells)
        mesh_version += 1
        refinement_cycles_this_step += 1

        number_new_cells_local = new_msh.topology.index_map(
            new_msh.topology.dim
        ).size_local
        number_new_cells_global = comm.allreduce(
            number_new_cells_local,
            op=MPI.SUM,
        )

        if rank == 0:
            print(
                f"adaptive: step={step}, "
                f"cycle={refinement_cycles_this_step}, "
                f"marked_cells={number_marked_global}, "
                f"total_cells={number_new_cells_global}",
                flush=True,
            )
        
        new_V_u, new_V_d, new_V_H = create_new_functionspaces(new_msh)
        
        new_u, new_u_old= transfer_new_and_old_fields_to_new_mesh(u, u_old, new_V_u)
        new_d, new_d_old = transfer_new_and_old_fields_to_new_mesh(d, d_old, new_V_d)
        new_H, new_H_old = transfer_new_and_old_fields_to_new_mesh(H, H_old, new_V_H)
        
        new_lmbda_c,new_mu_c, new_Gc_c, new_ell_c,new_k_residual_c, new_eta_viscosity_c,new_tau_c, new_body_force_c= create_new_constants(new_msh, du)
        
        new_u_top_value, new_zero, new_top_y_dofs, new_bcs_u = create_new_boundary_conditions(
            new_msh,
            new_V_u,
            current_u,
        )
        
        domain = new_msh
        tdim = domain.topology.dim
        fdim = tdim - 1
        
        V_u = new_V_u
        V_d = new_V_d
        V_H = new_V_H
        
        u = new_u
        u_old = new_u_old
        d = new_d
        d_old = new_d_old
        H = new_H
        H_old = new_H_old
        
        lmbda_c = new_lmbda_c
        mu_c = new_mu_c
        Gc_c = new_Gc_c
        ell_c = new_ell_c
        k_residual_c = new_k_residual_c
        eta_viscosity_c = new_eta_viscosity_c
        tau_c = new_tau_c
        body_force_c = new_body_force_c
        
        u_top_value = new_u_top_value
        zero = new_zero
        top_y_dofs = new_top_y_dofs
        bcs_u = new_bcs_u
        
        old_problem_H = problem_H
        old_problem_d = problem_d
        old_problem_u = problem_u
        old_reaction_form = reaction_form

        dx, ds, problem_H, problem_d, problem_u, reaction_form = create_new_problems(
            domain,
            V_u,
            V_d,
            V_H,
            u,
            u_old,
            d,
            d_old,
            H,
            H_old,
            bcs_u,
            mesh_version,
        )

        del old_problem_H, old_problem_d, old_problem_u, old_reaction_form
        gc.collect()
# - - - - - - - - - - - - - - - - - - - - - - - -  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
#                                    ^^^^^^    # For Adaptive Mesh Option #    ^^^^^^
# - - - - - - - - - - - - - - - - - - - - - - - -  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    step_time = time.perf_counter() - step_time_start

    load_value = load_calculator(top_y_dofs)
    load.append(load_value)
    displacement.append(current_u)


    if step % output_every == 0:
        domain.name = f"mesh_step_{step:05d}"
        xdmf_d.write_mesh(domain)
        xdmf_d.write_function(
            d,
            current_u,
            mesh_xpath=(
                f"/Xdmf/Domain/Grid[@Name='{domain.name}']"
            ),
        )

        max_d_local = np.max(d.x.array)
        max_H_local = np.max(H.x.array)

        max_d = comm.allreduce(max_d_local, op=MPI.MAX)
        max_H = comm.allreduce(max_H_local, op=MPI.MAX)

        if rank == 0:
            data = np.column_stack((displacement, load))
            np.savetxt(
                os.path.join(output, "load_displacement.csv"),
                data,
                delimiter=",",
                header="displacement_mm,load_kN",
                comments="",
            )

            print(
                f"step = {step:5d}, "
                f"u_top = {current_u:.6e}, "
                f"load = {load_value:.6e}, "
                f"max(d) = {max_d:.6e}, "
                f"max(H) = {max_H:.6e}, "
                f"eta/tau = {viscosity_coeff:.6e}, "
                f"step_time = {step_time:.2f} s",
                flush=True)
            
    # Store current solution for the next load step
    H_old.x.array[:] = H.x.array
    d_old.x.array[:] = d.x.array
    u_old.x.array[:] = u.x.array

    H_old.x.scatter_forward()
    d_old.x.scatter_forward()
    u_old.x.scatter_forward()

xdmf_d.close()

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
