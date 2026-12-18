import numpy as np
import scipy.special as spec
from scipy.interpolate import CubicSpline
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from Shooting import shooting
from Riccati_Solutions import Riccati_Solution, Riccati_Solver
from scipy.sparse import diags
from scipy.sparse.linalg import inv
from Shooting import shooting

#%%
def meta_analytical_matrix(r, d, ell):
    "Determine G_meta(r,r') as a matrix of values."
    alpha = 0.5 * np.sqrt((d-2)**2 + 4*ell*(ell+d-2))
    rr, rp = r[:, None], r[None,:]
    lo, hi = np.minimum(rr, rp), np.maximum(rr, rp)
    with np.errstate(all = "ignore"):
        pref = (rr * rp)**(1-d/2)
        G = pref * spec.ive(alpha, lo) * spec.kve(alpha, hi) * np.exp(lo-hi)
        #exponential at the end converts the exponential to regular bessels
        #ive = e^(-lo)*iv, kve = e^(hi)*kv
    return G


def besselK_log_deriv(alpha,r_max):
    num = spec.kve(alpha + 1, r_max)
    den = spec.kve(alpha, r_max)
    with np.errstate(invalid = 'ignore', divide = 'ignore'):
        ratio = num/den
    return alpha/r_max - ratio
    


def spectral_decomp(O, w, h,ell,  Bounce):
    #define the symmetrization matrices
    sw = np.sqrt(w)
    W_half = diags(sw, format= 'csc')
    W_min_half = diags(1/sw, format = 'csc')
    
    # Symmetrise usign a similarity transformation
    O_sym = W_half @ O @W_min_half
    #print(np.max(np.abs(O_sym - O_sym.T)))
    
    # Determine the eigenvals and eigenvecs
    vals, vecs = np.linalg.eigh(O_sym.toarray())
    keep = np.ones(len(vals), dtype=bool)
    
    #If in the bounce background and ell=1, then there is a zero mode. Isolate this.
    if Bounce==True and ell==1:
        # Determine the minimum/zero eigenvalue
        zero = np.argmin(np.abs(vals))
        keep[zero] = False
        #print(vals[zero])
    phi = vecs[:, keep]/sw[:, None]
    Greens = (phi/vals[keep])@phi.T / h
    return Greens




def RG_low_ell(r_eval, phi, lambdap, d, ell, phi_0, bounce=True):
    r_min = r_eval[0]
    r_max = r_eval[-1]
    h = r_eval[1] - r_eval[0]

    # weight, half step radii, and weight matrix
    w = r_eval**(d-1)
    r_half_min = (r_eval - 0.5*h)**(d-1)
    r_half_plu = (r_eval + 0.5*h)**(d-1)

    # Defining the potential
    if bounce:
        V_eff = ell*(ell + d-2)/r_eval**2 + 1 - \
            phi(r_eval) + 0.5 * lambdap*phi(r_eval)**2
        ksq = 1-phi_0 + lambdap*0.5*phi_0**2
    else:
        V_eff = ell*(ell + d-2)/r_eval**2 + 1
        ksq = 1

    # Defining the superdiagonal elements
    sup = -r_half_plu[:-1] / (h**2 * w[:-1])
    # Defining the subdiagonal
    sub = -r_half_min[1:] / (h**2 * w[1:])
    # Defining the diagonal
    diag = (r_half_plu + r_half_min)/(h**2 * w) + V_eff
    # Impose the boundary conditions via the operator matrix instead
    alpha = 0.5*np.sqrt((d-2)**2 + 4*ell*(ell + d-2))
    if ksq < 0:
        k = np.sqrt(-ksq)
        beta_min = ((1-d/2)/r_min * spec.jv(alpha, k*r_min) +
                    k*spec.jvp(alpha, k*r_min))/spec.jv(alpha, k*r_min)
    else:
        k = np.sqrt(ksq)
        beta_min = ((1-d/2)/r_min * spec.iv(alpha, k*r_min) +
                    k*spec.ivp(alpha, k*r_min))/spec.iv(alpha, k*r_min)

    diag[0] = (r_half_plu[0] +2* r_half_min[0] * 0.5 *
               h * beta_min)/(h**2 * w[0]) + V_eff[0]

    beta_max = (1-d/2)/r_max + besselK_log_deriv(alpha, r_max)
    diag[-1] = r_half_min[-1]/(h**2 * w[-1]) + \
        V_eff[-1] - r_half_plu[-1]*beta_max/(h * w[-1])

    # Combining the sub, super and diagonals:
    #O = np.diag(diags) + np.diag(sup, k=1) + np.diag(sub, k=-1)
    O = diags([sub, diag, sup], [-1, 0, 1], format = 'csc')

    #Use spectral decomposition for both angular modes
    G = spectral_decomp(O,w,h, ell, bounce)
    return G


def RG_low_ell_extrapolated(r_min, r_max,N, phi, lambdap, d, ell,phi_0, bounce=True):
    N1 = 2*(N-1) + 1
    N2 = 4*(N-1) + 1
    
    r_evals = [np.linspace(r_min, r_max, N),np.linspace(r_min, r_max, N1), np.linspace(r_min, r_max, N2)] 
    Greens = []
    for i in range(3):
        Greens.append(RG_low_ell(r_evals[i], phi, lambdap, d, ell,phi_0, bounce))
    G = (64 * (Greens[2])[::4, ::4] - 20 * (Greens[1])[::2, ::2] + Greens[0])/45
    #G1 = (4*(Greens[1])[::2,::2] - Greens[0])/3
    return G
    



def compute_stack_entry(l, r_eval, phi_vals, r_min, r_max, d, phi_0, lambdap):
    #start = time.time()
    phi = CubicSpline(r_eval, phi_vals)
    N = len(r_eval)
    G_phi = np.zeros((N, N))
    #determines the difference for low l values
    if l in (0,1):
        return l, RG_low_ell_extrapolated(r_min, r_max, N, phi, lambdap, d, l,phi_0) - RG_low_ell_extrapolated(r_min, r_max, N, phi, lambdap, d, l,phi_0, False)
    #determines the metastable propagator from riccati integration
    elif l>60:
        G_meta = np.zeros((N,N))
        IS_met, OS_met = Riccati_Solver(r_min, r_max, d, l, phi_0, lambdap, phi, False, r_eval)
        
        for i in range(N):
            rp = r_eval[i]
            G_meta[:,i] = Riccati_Solution(r_eval, rp, d, l, IS_met, OS_met, phi_0,lambdap, False, phi, r_eval, tol = 1e-2, Check = (i==0))
    else:
        G_meta = meta_analytical_matrix(r_eval, d, l)
    if l<=20:
        method = 'DOP853'
        IS, OS = Riccati_Solver(r_min, r_max, d, l, phi_0, lambdap, phi, True, r_eval, Method = method)
    else:
        IS, OS = Riccati_Solver(r_min, r_max, d, l, phi_0, lambdap, phi, True, r_eval)
   
    for i in range(N):
        rp = r_eval[i]
        G_phi[:,i] =Riccati_Solution(r_eval, rp, d, l, IS, OS, phi_0,lambdap, True, phi, r_eval, tol = 1e-2, Check = (i==0))
    #print(f"ell = {l}, time = {time.time()-start:.2f} s")
    return l, G_phi - G_meta
    
def build_propagator_difference_stack(d, lambdap, r_eval, L_max, r_min, r_max, max_workers = None):
    #1) Shooting solution
    R, solution, phi_0 = shooting(d, lambdap, r_min, r_max, r_eval)
    phi = CubicSpline(R, solution)(r_eval)
    #2) Initialisation of the stacks
    N = len(r_eval)
    Stack = np.empty((L_max, N, N))
    for i in tqdm(range(L_max)):
        _, Stack[i] = compute_stack_entry(i, r_eval ,phi,r_min, r_max, d, phi_0, lambdap)
    #with ThreadPoolExecutor(max_workers=max_workers) as executor:
    #     futures = [executor.submit(compute_stack_entry,l, r_eval, solution, r_min, r_max, d, phi_0, lambdap) for l in range(L_max)]
    #     for future in tqdm(as_completed(futures), total=L_max, desc="Computing Stack"):
    #         l_res, res = future.result()
    #         Stack[l_res] = res
    #import multiprocessing as mp
    #with ProcessPoolExecutor(max_workers=max_workers,
    #                     mp_context=mp.get_context("forkserver")) as executor:
    #     futures = [executor.submit(compute_stack_entry,l, r_eval, solution, r_min, r_max, d, phi_0, lambdap) for l in range(L_max)]
    #     for future in tqdm(as_completed(futures), total=L_max, desc="Computing Stack"):
    #         l_res, res = future.result()
    #         Stack[l_res] = res
            #print(f"Completed ell = {l_res}")
    return phi, Stack, phi_0

def build_propagator_difference_stack_test(d, lambdap,r_eval,  L_max, r_min, r_max,N_datapoints,  max_workers = None):
    r_phi = np.linspace(r_min, r_max, N_datapoints[-1])
    #1) Shooting solution
    R, solution, phi_0 = shooting(d, lambdap, r_min, r_max, r_phi)
    phi = CubicSpline(R, solution)(r_eval)
    #2) Initialisation of the stacks
    N = len(r_eval)
    Stack = np.empty((L_max, N, N))
    for i in tqdm(range(L_max)):
        _, Stack[i] = compute_stack_entry(i, r_eval ,phi,r_min, r_max, d, phi_0, lambdap)
    #with ThreadPoolExecutor(max_workers=max_workers) as executor:
    #     futures = [executor.submit(compute_stack_entry,l, r_eval, solution, r_min, r_max, d, phi_0, lambdap) for l in range(L_max)]
    #     for future in tqdm(as_completed(futures), total=L_max, desc="Computing Stack"):
    #         l_res, res = future.result()
    #         Stack[l_res] = res
    #import multiprocessing as mp
    #with ProcessPoolExecutor(max_workers=max_workers,
    #                     mp_context=mp.get_context("forkserver")) as executor:
    #     futures = [executor.submit(compute_stack_entry,l, r_eval, solution, r_min, r_max, d, phi_0, lambdap) for l in range(L_max)]
    #     for future in tqdm(as_completed(futures), total=L_max, desc="Computing Stack"):
    #         l_res, res = future.result()
    #         Stack[l_res] = res
            #print(f"Completed ell = {l_res}")
    return phi, Stack
