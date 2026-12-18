from scipy.integrate import cumulative_trapezoid, simpson
import numpy as np
import scipy.special as spec
from scipy.interpolate import CubicSpline
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor, as_completed
from tqdm.notebook import tqdm
import math
import mpmath as mp


def safe_polylog_real(s, z):
    s_val = float(s)
    z_val = float(z)

    if z_val == 0.0:
        return 0.0

    if np.isclose(z_val, 1.0, atol=1e-12) or z_val >= 1.0:
        return 0.0
        #The diagonal values are handled separately by Sigma_1, so set this contribution to 0.

    return float(mp.fp.polylog(s_val, z_val).real)

"Global terms are not passed onto functions."
#determining Delta^{WKB}_{\ell}
def Delta_WKB(d, ell, phi, r_eval, lambdap):
    """
    Determines Delta^WKB per ell in the coincident limit. 
    """
    phi_r = phi(r_eval)
    #Bounce profile and its relevant derivatives
    dphi1 = phi.derivative(1)(r_eval)
    dphi2 = phi.derivative(2)(r_eval)
    lbar = ell + d/2 -1
    
    #Expansion parameter
    eps=lbar**-1
    #Prefactor
    prefactor = r_eval**(2-d) * eps**3 * 0.5
    Vpp = (1-phi_r + 0.5 * lambdap * phi_r**2)
    V3p = lambdap*phi_r - 1

    #Defining the WKb expansion terms
    S_20 = 0.5 * r_eval**2
    S_2s = 0.5 * r_eval**2 * Vpp
    S_40 = 0.5*r_eval**2 - r_eval**4/8
    S_4s = 1/8 * (4 * Vpp*r_eval**2 + 5* r_eval**3 * dphi1 * V3p + r_eval**4*(dphi2 * V3p+dphi1**2*lambdap-Vpp**2))
    Numerator = S_20 - S_2s + eps**2 * (S_40 - S_4s)

    #Denominator
    f0 = 1 + eps**2 * S_20 + eps**4 * S_40
    fs = 1 + eps**2 * S_2s + eps**4 * S_4s
    Denominator = f0 * fs

    # Final Value
    DeltaWKB = prefactor * Numerator /Denominator

    return DeltaWKB


def S_terms(r, phi,dphi, d2phi, lam):
    V2p = 1 - phi + 0.5 * lam*phi**2
    V3p = lam*phi - 1
       
    S2 = 0.5*cumulative_trapezoid(r*V2p, r, initial=0)
    S3 = -0.25 * r**2 * V2p
    S4 = 1/8 * (2 * r**2*V2p + r**3*dphi*V3p - cumulative_trapezoid(r**3 * V2p**2, r, initial=0))
    
    S2p = 0.5*r**2*V2p
    S4p = 0.125*(4*r**2*V2p + 5*r**3*dphi*V3p +r**4*(d2phi*V3p+lam*dphi**2-V2p**2))
    return S2, S3, S4, S2p, S4p

def Delta_WKB_matrix(r_eval, lambdap, p, ell, d):
    lbar = ell + d/2 -1
    #Expansion parameter
    eps=lbar**-1
    dphi = p.derivative(1)(r_eval)
    d2phi = p.derivative(2)(r_eval)
    phi = p(r_eval)
    
    z0 = np.zeros_like(r_eval)
    
    Ss = S_terms(r_eval, phi, dphi,d2phi, lambdap)
    S0 = S_terms(r_eval, z0, z0, z0, lambdap)
    
    #definition of f_s and f_0, which are defined in r'
    f_s = (2*(1 + eps**2*Ss[3] + eps**4 * Ss[4]))[None, :]
    f_0 = (2*(1 + eps**2*S0[3] + eps**4 * S0[4]))[None, :]
    
    prefactor = eps * (r_eval[:,None] * r_eval[None,:])**(1-d/2) /f_s
    
     
    def left_branch(f_s, f_0, S0, Ss):
        D2s = Ss[0][:,None] - Ss[0][None,:]
        D3s = Ss[1][:,None] - Ss[1][None,:]
        D4s = Ss[2][:,None] - Ss[2][None,:]
        D20 = S0[0][:,None] - S0[0][None,:]
        D30 = S0[1][:,None] - S0[1][None,:]
        D40 = S0[2][:,None] - S0[2][None,:]
        
        pref = (np.minimum(r_eval[:,None],r_eval[None,:])/np.maximum(r_eval[:,None],r_eval[None,:]))**lbar
        
        exp1 = pref * (1 + eps * D2s + eps**2*(D3s + D2s**2/2) + eps**3*(D4s + D2s*D3s + D2s**3/6))
        exp2 = pref * f_s/f_0 *(1 + eps * D20 + eps**2*(D30 + D20**2/2) + eps**3*(D40 + D20*D30 + D20**3/6))
        
        return exp1 - exp2
    def right_branch(f_s, f_0, S0, Ss):
        D2s = Ss[0][:,None] - Ss[0][None,:]
        D3s = Ss[1][:,None] - Ss[1][None,:]
        D4s = Ss[2][:,None] - Ss[2][None,:]
        D20 = S0[0][:,None] - S0[0][None,:]
        D30 = S0[1][:,None] - S0[1][None,:]
        D40 = S0[2][:,None] - S0[2][None,:]
        
        pref = (np.minimum(r_eval[:,None],r_eval[None,:])/np.maximum(r_eval[:,None],r_eval[None,:]))**lbar
        
        exp1 = pref * (1 - eps * D2s + eps**2*(D3s + D2s**2/2) - eps**3*(D4s + D2s*D3s + D2s**3/6))
        exp2 = pref * f_s/f_0 *(1 - eps * D20+ eps**2*(D30 + D20**2/2) - eps**3*(D40 + D20*D30 + D20**3/6))
    
        return exp1-exp2
    
    mask = r_eval[:,None]<=r_eval[None, :]
    Delta = prefactor * np.where(mask,left_branch(f_s, f_0, S0, Ss), right_branch(f_s, f_0, S0, Ss))

    diagonals = Delta_WKB(d, ell, p,r_eval, lambdap)
    for i in range(len(r_eval)):
        Delta[i,i] = diagonals[i]
    return Delta

def Sum_Delta_wkb_diagonal(L_wkb, d, r, phi, r_eval, lambdap):
    "determines the sum of h(ell) * Delta^WKB_{ell}(r,r)"
    kappa = d/2 - 1

    #S1
    S1_terms = []
    for l in (range(2, L_wkb+1)):
        S1_terms.append(h_of_l(l, d) * Delta_WKB(d, l, phi, r_eval, lambdap))
    S1 = np.sum(np.array(S1_terms), axis = 0)

    #S2
    pref =  r**(2-d) / (4*np.pi)**(kappa + 0.5)
    S2 = pref * (spec.zeta(5-d) - 3*kappa*spec.zeta(6-d) + 6*kappa**2 * spec.zeta(7-d))


    #S3
    S3_terms = []
    for l in (range(1, L_wkb+1)):
        S3_terms.append((l**(d-5) - 3*kappa*l**(d-6) + 6 * kappa**2 * l**(d-7)))
    S3 = pref * np.sum(np.array(S3_terms))

    Sigma_1 = S1 + S2 - S3
    return Sigma_1

def h_of_l(ell, d):
    kappa = d/2 - 1
    log_T1 = np.log(2) - (kappa + 0.5) * np.log(4*np.pi)
    T2 = (ell + kappa) / (ell + 2*kappa)
    log_T3 = spec.gammaln(ell + 2*kappa + 1) - spec.gammaln(ell + 1) - spec.gammaln(kappa + 0.5)
    return np.exp(log_T1 + log_T3) * T2


def extrapolate(Sn, Sn_1, Sn_2, N):
    """
    Performs the Richardson extrapolation. 
    R_N = (N^2 S_N - 2(N+1)^2 S_{N+1} + (N+2)^2 S_{N+2})/2
    
    Parameters
    ---------
    Sn: ndarray
        partial sum up to order N
    Sn_1: ndarray
        partial sum up to order N+1
    Sn_2: ndarray
        partial sum up to order N+2
    N: float
        Order of the first partial sum.
        
    Returns
    -------
    R_n: ndarray
        Extrapolated sum value given order N.
    """
    T1 = N**2 * Sn
    T2 = -2*(N+1)**2 * Sn_1
    T3 = (N+2)**2 * Sn_2
    
    R_N = 0.5*(T1 + T2 + T3)
    return R_N


def sigma_1_2(r_eval, L_wkb, L_max, d, phi, stack, lambdap):
    #Extract the diagonals from the stack
    diags_stack = np.diagonal(stack, axis1 = 1, axis2 = 2)
    
    kappa = d/2 - 1

    #S1
    S1 = np.zeros(len(r_eval))
    for l in (range(2, L_wkb+1)):
        S1+= h_of_l(l, d) * Delta_WKB(d, l, phi, r_eval,lambdap)

    #S2
    pref =  r_eval**(1-d) / (4*np.pi)**(kappa + 0.5)
    S2 = pref * (spec.zeta(5-d) - 3*kappa*spec.zeta(6-d) + 6*kappa**2 * spec.zeta(7-d))

    #S3
    S3_terms = 0
    for l in (range(1, L_wkb+1)):
        S3_terms+= l**(d-5) - 3*kappa*l**(d-6) + 6 * kappa**2 * l**(d-7)
    S3 = pref * S3_terms

    Sigma_1 = S1 + S2 - S3
    
    Sigma_2 = np.zeros(len(r_eval))
    for l in range(L_max-1):
        if l in (0,1):
            delta = diags_stack[l]
        else:
            delta = diags_stack[l] - Delta_WKB(d, l, phi, r_eval, lambdap)
        Sigma_2 += h_of_l(l, d) * delta
        del delta
    return Sigma_1, Sigma_2


def sigma_1_and_2(r_eval, L_wkb, L_max, d, phi, stack, lambdap):
    A1, B1 = sigma_1_2(r_eval, L_wkb, L_max-1, d, phi, stack, lambdap)
    A2, B2 = sigma_1_2(r_eval, L_wkb+1, L_max, d, phi, stack, lambdap)
    A3, B3 = sigma_1_2(r_eval, L_wkb+2, L_max+1, d, phi, stack, lambdap)
    
    sig1 = extrapolate(A1, A2, A3, L_wkb)
    sig2 = extrapolate(B1, B2, B3, L_max)
    
    return sig1+sig2



def compute_sigma_3_chunk(N,Nt,A, B, kappa, d, ell_chunk, r, lambdap, phi_vals, z, prefactor, mask_l, t_eval):
    """
    Compute the S1 and S3 contributions to Sigma_3 contributions per ell chunk
    """
    phi = CubicSpline(r, phi_vals)
    #Initialise the chunk contributions
    S1_chunk = np.zeros((Nt,N,N))
    S3_chunk = np.zeros((N,N))

    #Loop over ell:
    for ell in (ell_chunk):
        ell = float(ell)
        h_l = h_of_l(ell, d)

        #S1 contribution
        jacobi_vals = spec.eval_jacobi(int(ell), kappa - 0.5, kappa - 0.5, t_eval)#shape (Nt)
        jacobi_vals[0] = (-1)**int(ell)
        jacobi_vals[-1] = 1
        #print("Jacobi finite:", np.isfinite(jacobi_vals).all())
        #if ell == 1031:
            #print("d, kappa:", d, kappa)
            #print("alpha:", kappa - 0.5)
            #print("t_eval[0]:", repr(t_eval[0]))
            #print("endpoint:", spec.eval_jacobi(
            #   ell, kappa-0.5, kappa-0.5, t_eval[0]
            #))
            #print("Full Jacobi array:", jacobi_vals)
        delta_wkb = Delta_WKB_matrix(r, lambdap, phi, ell, d)#shape (N,N)
        #Broadcasting 
        S1_chunk+= h_l * delta_wkb[None, :,:] * jacobi_vals[:,None, None]

        #S3 contribution
        z_kappa = (r[:,None]*r[None,:])**(1-d/2)*z**kappa
        S3_chunk += np.where(
            mask_l,
            z_kappa * z**ell * (A * ell**(d-4) + (B - 2*kappa*A) * ell**(d-5)),
            z_kappa * z**ell * (-A * ell**(d-4) + (B + 2*kappa*A) * ell**(d-5))
        )
    return S1_chunk, S3_chunk
    

def Sigma_3(L_wkb,d, r, phi, lambdap, t_eval, max_workers = 8):
    kappa = float(d/2 -1)
    r = r.astype(np.float64)
    N = len(r)
    Nt = len(t_eval)
    
    phi_vals = phi(r)
    dphi = phi.derivative(1)(r)
    d2phi = phi.derivative(2)(r)

    #Split the WKB sum into chunks
    ell_values = list(range(2,L_wkb+1))
    ell_chunks = np.array_split(ell_values, max_workers)
    ell_chunks = [chunk for chunk in ell_chunks if len(chunk)>0]

    #Initialise the Output arrays
    S1_total = np.zeros((Nt, N,N))
    S3_total = np.zeros((N,N))
       
    #Use the S_terms function
    z0 = np.zeros_like(r)
    S_saddle = S_terms(r,phi_vals, dphi, d2phi, lambdap)
    S_meta = S_terms(r,z0, z0, z0, lambdap)
    
    dS2_sad = (S_saddle[0])[:,None] - (S_saddle[0])[None, :]
    dS2_met = (S_meta[0])[:,None] - (S_meta[0])[None, :]
    dS3_sad = (S_saddle[1])[:,None] - (S_saddle[1])[None, :]
    dS3_met = (S_meta[1])[:,None] - (S_meta[1])[None, :]
    
    #Definition of the terms in F_tilde
    A = dS2_sad - dS2_met
    B = dS3_sad - dS3_met + 0.5*(dS2_sad**2 - dS2_met**2) - (S_saddle[3] - S_meta[3])
    
    #define the masks
    mask = r[:,None]<=r[None, :]
    
    #Creating the argument for the Polylog function
    min_r = np.minimum(r[:,None], r[None, :])
    max_r = np.maximum(r[:,None], r[None, :])
    z = min_r/max_r
    sign = np.where(mask, 1.0, -1.0)
    
    #Determine the polylogs
    vec_polylog = np.frompyfunc(safe_polylog_real, 2, 1)
    Poly_1 = np.asarray(vec_polylog(4-d, z), dtype = np.float64)
    Poly_2 = np.asarray(vec_polylog(5-d, z), dtype = np.float64)

    prefactor = (r[:,None]*r[None,:])**(1-d/2)
    
    Bracket = z**kappa * (sign*A * Poly_1 + (B-2*kappa*sign*A) * Poly_2)
    S2 = prefactor * Bracket
#    with ThreadPoolExecutor(max_workers = max_workers) as executor:
#         futures = [executor.submit(compute_sigma_3_chunk, N, Nt, A, B, kappa, d, chunk, r, lambdap, phi_vals,z, prefactor, mask, t_eval)
#                    for chunk in ell_chunks]
# #N,Nt,A, B, kappa, d, ell_chunk, r, lambdap, phi_vals, z, prefactor, mask_l
#         for future in tqdm(as_completed(futures), total = len(futures), desc = "Sigma_3 chunks"):
#             S1_chunk, S3_chunk = future.result()
#             S1_total += S1_chunk
#             S3_total += S3_chunk
    for chunk in tqdm(ell_chunks):
        S1_chunk, S3_chunk = compute_sigma_3_chunk(N, Nt, A, B, kappa, d, chunk, r, lambdap, phi_vals, z, prefactor, mask, t_eval)
        S1_total += S1_chunk
        S3_total += S3_chunk
    
    S_tot = S1_total - S3_total[None, :,:] + S2[None, :,:]
    #computing the diagonals
    diag_vals = Sum_Delta_wkb_diagonal(L_wkb,d,r, phi, r, lambdap)
    #Simplification along the diagonals
    ind = np.arange(N)
    S_tot[:,ind,ind] = diag_vals[ind]
    return S_tot

def Sigma_4(r_eval, t_eval, L_max, d, lambdap, phi, stack):
    kappa_new = d/2 - 1.5
    N = len(r_eval)
    Nt = len(t_eval)
    #Initialisation of matrix
    S = np.zeros((Nt, N, N))
    #main loop
    for l in range(L_max):
        if l in (0,1):
            delta = stack[l]
        else:
            delta = stack[l] - Delta_WKB_matrix(r_eval, lambdap, phi, l, d)
        S+=(h_of_l(l, d) * delta)[None, :,:] * spec.eval_jacobi(l, kappa_new, kappa_new, t_eval)[:,None,None]
    return S


def sigma_34_integrals(L_wkb,L_max,stack,r_eval, d, phi, lambdap, t_eval, rows = 50):
    L1 = [L_wkb, L_wkb+1, L_wkb+2]
    L2 = [L_max-2, L_max-2, L_max]
    S3 = []
    S4=[]
    for i in L1:
        S3.append(Sigma_3(i, d, r_eval, phi, lambdap, t_eval))
        print('Computed S_3')
    Sig3 = extrapolate(S3[0], S3[1], S3[2] ,L_wkb)
    print('computed S_3 extrapolated')
    for i in L2:
        S4.append(Sigma_4(r_eval, t_eval, i, d, lambdap, phi, stack))
        print('Computed S_4')
    Sig4 = extrapolate(S4[0], S4[1], S4[2], L_max)
    print('Computed Sigma_4 extrapolated')
    sigma_34 = Sig3 + Sig4
    #define the integration weight
    w = ((1-t_eval**2)**(d/2-1.5)).astype(np.float32)[:,None, None]
    N = len(r_eval)
    #definition of the metastable propagator
    rho = np.sqrt((r_eval**2)[None,:, None] + (r_eval**2)[None,None,:] - 2* r_eval[None,:,None] * r_eval[None, None,:] * t_eval[:,None, None])
    with np.errstate(all = 'ignore'):
        expo = np.exp(-rho)/(4*np.pi*rho)
        exp = np.where(rho==0, -1/(4*np.pi), expo)
    
    Int_S = [np.empty((N,N), dtype = np.float32) for _ in range(3)]
    for i in tqdm(range(0, N,rows)):
        blk = sigma_34[:,i:i+rows, :]
        meta_blk = exp[:,i:i+rows, :]
        Int_S[0][i:i+rows, :] = simpson(w*blk**3, x = t_eval, axis=0)
        Int_S[1][i:i+rows, :] = simpson(w*meta_blk*blk**2, x = t_eval, axis=0)
        Int_S[2][i:i+rows, :] = simpson(w*meta_blk**2*blk, x=t_eval, axis=0)
    return Int_S

  

