import numpy as np
from scipy.integrate import simpson
import scipy.special as spec
from Stack_Builder import RG_low_ell_extrapolated



def double_bubble_integral(S_tot,r_eval, d):
    """
    Determines the contribution of the double-bubble diagram, in the form expressed in the supporting document.
   

    Parameters
    ----------
    Sigma_1 : ndarray
        Sum of the WKB approximation difference times the degeneracy factor from ell=0 to infinity.
    Sigma_2 : ndarray
        Sum of the degeneracy factor times delta, where delta = g_phi - g_meta - Delta^WKB.
    r_eval : array
        radial coordinates
    d : float
        number of dimensions

    Returns
    -------
    float
        Value of the double bubble integral for a given value of the dimensionless coupling.

    """
    
    integrand = r_eval**(d-1) * (S_tot**2 - S_tot * 0.5/np.pi)
    S_dsphere =  2 * np.pi**(d/2) / spec.gamma(d/2)
    return S_dsphere * simpson(integrand, r_eval)

def dumbbell_integral(stack,sigma_12,d, r_eval, phi, lambdap, phi_0):
    """
    

    Parameters
    ----------
    stack : TYPE
        DESCRIPTION.
    sigma_1 : TYPE
        DESCRIPTION.
    sigma_2 : TYPE
        DESCRIPTION.
    d : TYPE
        DESCRIPTION.
    r_eval : TYPE
        DESCRIPTION.
    phi : TYPE
        DESCRIPTION.
    lambdap : TYPE
        DESCRIPTION.

    Returns
    -------
    Value : TYPE
        DESCRIPTION.

    """
    kappa = d/2-1
    Pref = 2 * np.pi**(d/2) / spec.gamma(d/2) * 2 * np.pi**((d-1)/2) / spec.gamma((d-1)/2) * kappa * spec.gamma(kappa)*\
        (4*np.pi)**(-2) *0.5 * (np.pi)**(kappa-1)
    
    radial_pref = (r_eval**(d-1))[:,None] *(r_eval**(d-1))[None, :]
    f = lambdap**2* phi(r_eval)[:,None] * phi(r_eval)[None,:] - lambdap*(phi(r_eval)[:,None] + phi(r_eval)[None,:])
    
    sigma_12_bar = np.subtract(sigma_12, 0.25/np.pi)
    
    delta_0 = stack[0]
    
    g_phi_0 = RG_low_ell_extrapolated(r_eval[0], r_eval[-1],len(r_eval), phi, lambdap, d, 0, phi_0 ,True)
    
    Integrand_1 = f* sigma_12_bar[:,None]*sigma_12_bar[None, :]
    
    Integrand_2 =  (sigma_12[:, None]* sigma_12[None, :]-0.25/np.pi *(sigma_12[:, None] + sigma_12[None,:])) * g_phi_0
    
    Integrand_3 =  delta_0 * (1/(4*np.pi))**2
    
    Integrand = radial_pref*(Integrand_1 + Integrand_2+ Integrand_3)
    
    Value = Pref * simpson(simpson(Integrand, x=r_eval, axis = -1), x = r_eval, axis=-1)
    return Value

def sunset_integral(moments, r_eval, phi, lambdap, t_eval, d, Lam = 0.03):
    #Extraction of the moments for most of the integrals
    I0 = moments[0]
    I1 = moments[1]
    I2 = moments[2]
    
    #Definition of variables, broadcasting, and intervals
    phi_r = phi(r_eval)
    gamma_E = 0.57721566490153286060651209008240243 #Euler-Mascheroni constant
    
    #intervals and broadcasting necessary for I_4
    x = r_eval[None,:,None]
    N=len(r_eval)
    y_eval = np.geomspace(Lam, r_eval[-1], N)
    y = y_eval[None, None,:]
    t = t_eval[:,None, None] 
    
    #Integration weights
    w_radial = (r_eval[:,None] * r_eval[None,:])**(d-1) #necessary for every integral except I_4
    w_angular = (1 - t**2)**((d-3)*0.5) #necessary for I_4_outer
    w_r = r_eval**(d-1)
    
    #Prefactors
    S_d_minus_1 = 2 * np.pi**(d/2) / spec.gamma(d/2)
    S_d_minus_2 = 2 * np.pi**((d-1)/2) / spec.gamma((d-1)/2)
    bulk_pref = S_d_minus_1 * S_d_minus_2
    I_4_inner_pref = S_d_minus_1 / (4 * np.pi)**2
    I_4_outer_pref = S_d_minus_1*S_d_minus_2/(4*np.pi)**3
    
    #Define the spacially dependent coupling function f(x,y)
    f = lambdap**2 *phi_r[:,None] * phi_r[None,:] - lambdap*(phi_r[:,None] + phi_r[None,:]) #general f(r,r')
    f_xx = lambdap**2 * phi_r**2 - 2*lambdap * phi_r #one dimensional function f(x,x) for I_4_inner
    rho_plus = np.sqrt(np.maximum(x**2 + y**2 + 2*x*y*t,0)) #change of variables |x+y|
    f_xrhop = lambdap**2 * phi_r[None, :, None] * phi(rho_plus) - lambdap*(phi_r[None,:, None] + phi(rho_plus)) #f(x, rho_+) neessary for I_4_outer
    
    #Considering first the inner integral, already renormalized - pole removed
    I_4_inner_integrand = r_eval**(d-1) * f_xx * (np.log(Lam) + gamma_E + 0.5 - 3*Lam)
    I_4_inner = I_4_inner_pref * simpson(I_4_inner_integrand, x = r_eval)
    
    #Consider now the I_4_outer
    #Perform first the integral over t:
    t_integral_outer = simpson(f_xrhop * w_angular, x = t_eval, axis = 0)
    #Add the y dependent terms for the integral
    y_integral_outer_integrand = t_integral_outer * np.exp(-3 * y_eval) / y_eval
    #integrate over the variable y, fromm Lambda to "infinity"
    y_integral_outer = simpson(y_integral_outer_integrand, x = y_eval, axis = -1)
    #Final integration over x, add prefactors
    I_4_outer = I_4_outer_pref * simpson(w_r * y_integral_outer, x = r_eval)
    
    #Final result for I_4
    I_4 = I_4_outer + I_4_inner
    
    #Considering now ALL other contributions at once, since these do not require renormalization
    Integrand = w_radial * (f * (I0 + I1 + I2) + I0 + I1 + I2 )
    #integrate and multiply by the prefactor
    Bulk = bulk_pref * simpson(simpson(Integrand, x=r_eval, axis = -1), x = r_eval)
    
    return I_4 + Bulk
    
    
    
    