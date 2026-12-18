import time
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
from Shooting import shooting_test, shooting
import numpy as np
import pytest
from scipy.optimize import curve_fit
from tqdm import tqdm
from scipy.integrate import simpson
"""
The purpose of this file is to define pytest functions allowing for the spot-testing of different parameters, but also to 
provide a more complete test, to be run once as a baseline, to show the behaviour of the function in question as parameters
are varied, allowing us to estimate the error of the function in terms of those parameters.

"""

# %%
#Functional behaviour
# %%

D, LAM = 3, 0.2
BASE = dict(r_min = 0.01, r_max = 10, n = 1000, h = np.linspace(0.01,10, 1000)[1] -np.linspace(0.01,10, 1000)[0], tolerance = 1e-8)

def run(**over):
    p = {**BASE, **over}
    r_eval = np.arange(p['r_min'], p['r_max'], p['h'])
    t_0 = time.perf_counter()
    R, phi, phi_0, idx = shooting_test(D, LAM, p['r_min'], p['r_max'] ,r_eval, tolerance = p['tolerance'])
    return dict(R=R, phi = phi, phi_0 = phi_0, time = time.perf_counter() - t_0)

def study(name, values, ref_vals):
    """
    Parameters
    ----------
    name : string
        Variable to be tested, e.g. 'r_min' .
    values : array
        Values of name to be iterated.
    ref_vals : float
        strict value of _name_ to compare the runs to, in order to determine the error.

    Returns
    -------
    TYPE
        Maximum difference on the bounce, phi_0 and cost of achieving said precision.

    """
    
    ref = run(**{name: ref_vals})
    err_phi, err_phi_0, cost = [],[],[]
    for v in tqdm(values):
        out = run(**{name: v})
        r_cut = np.arange(0.02, 10,BASE['h'])
        err_phi.append(np.max(np.abs((CubicSpline(out['R'], out['phi'])(r_cut) - CubicSpline(ref['R'], ref['phi'])(r_cut))/CubicSpline(ref['R'], ref['phi'])(r_cut))))
        err_phi_0.append(np.abs((out['phi_0'] - ref['phi_0'])/ref['phi_0']))
        cost .append(out['time'])
    return np.array(err_phi), np.array(err_phi_0), np.array(cost)

def fn_fit(x,alpha, beta):
    return beta * x + alpha

def fit(x, y):
    vals, pcov = curve_fit(fn_fit, np.log(x) , np.log(y))
    error_vals = np.sqrt(np.diag(pcov))
    return vals, error_vals

# %%
#Test vs r_min
r_mins = np.logspace(-2, -3, 6)
e0, ep, t = study('r_min', r_mins, ref_vals= 1e-4)

# %%

fig, ax = plt.subplots(1, 2, figsize = (10, 4))
ax[0].loglog(r_mins, e0,'o-', label = r'$\Delta \phi_0$')
ax[0].loglog(r_mins, ep, 's-', label = r'$max|\Delta\phi|$')
ax[1].plot(t, ep, 'o-')
ax[0].set_xlabel('r_min'); ax[0].set_ylabel('Errors vs reference')
ax[1].set_xlabel('Time for configuration'); ax[1].set_ylabel('Bounce error vs reference')
ax[0].legend()
plt.tight_layout()
plt.show()
e0_scaling, e0_scaling_err = fit(r_mins, e0)
ep_scaling, ep_scaling_err = fit(r_mins, ep)

# %%
#Test vs r_max
r_maxs = np.logspace(1, np.log(14), 6)
e0, ep, t = study('r_max', r_maxs, ref_vals= 16)
fig, ax = plt.subplots(1, 2, figsize = (10, 4))
#ax[0].plot(r_maxs, e0,'o-', label = r'$\Delta \phi_0$')
ax[0].plot(r_maxs, ep, 's-', label = r'$max|\Delta\phi|$')
ax[1].plot(t, ep, 'o-')
ax[0].set_xlabel('r_max'); ax[0].set_ylabel('Errors vs reference')
ax[1].set_xlabel('Time for configuration'); ax[1].set_ylabel('Bounce error vs reference')
#ax[0].legend()
plt.tight_layout()
plt.show()
e0_scaling, e0_scaling_err = fit(r_maxs, e0)
ep_scaling, ep_scaling_err = fit(r_maxs, ep)
print(e0_scaling, e0_scaling_err)
print(ep_scaling, ep_scaling_err)

# %%
#test vs N
h_max = np.linspace(BASE['r_min'], BASE['r_max'], 750)[1]-np.linspace(BASE['r_min'], BASE['r_max'], 750)[0]
h_min = np.linspace(BASE['r_min'], BASE['r_max'], 2000)[1] - np.linspace(BASE['r_min'], BASE['r_max'], 2000)[0]
spacings = np.logspace(np.log(h_min), np.log(h_max), 6)
e0, ep, t = study('h', spacings, ref_vals= BASE['h'])
fig, ax = plt.subplots(1, 2, figsize = (10, 4))
ax[0].loglog(spacings, e0,'o-', label = r'$\Delta \phi_0$')
ax[0].loglog(spacings, ep, 's-', label = r'$max|\Delta\phi|$')
ax[1].loglog(spacings, t, 'o-')
ax[0].set_xlabel('h'); ax[0].set_ylabel('Errors vs reference')
ax[1].set_xlabel('Time for configuration'); ax[1].set_ylabel('Bounce error vs reference')
ax[0].legend()
plt.tight_layout()
plt.show()
e0_scaling, e0_scaling_err = fit(spacings, e0)
ep_scaling, ep_scaling_err = fit(spacings, ep)
print(e0_scaling, e0_scaling_err)
print(ep_scaling, ep_scaling_err)
# %%
#Pytest spot-testing functions
# %%
R_MIN, R_MAX, N = BASE['r_min'], BASE['r_max'], 1000
R0 = np.lisnpace(R_MIN, R_MAX, N)

def solve(r_min = R_MIN, r_max = R_MAX, n= N):
    r_eval = np.linspace(r_min, r_max, n)
    return shooting_test(D, LAM, r_min, r_max, r_eval)

@pytest.fixture(scope = "module")
def reference():
    return solve()

@pytest.mark.slow
@pytest.mark.parametrize("r_max", [10.5,11,11.5,12,12.5])
def test_independence_of_r_max(reference, r_max):
    R, sol,phi_0, _  = solve(r_max = r_max)
    _, sol_ref, phi_0_ref, _ =reference
    assert phi_0 == pytest.approx(phi_0_ref, abs = 1e-6)
    diff = np.abs(CubicSpline(R, sol)(R0) - CubicSpline(R, sol_ref)(R0))
    assert diff.max() <1e-6

@pytest.mark.slow
@pytest.mark.parametrize("r_min", [0.001, 0.005, 0.01])
def test_independence_of_r_min(reference, r_min):
    R, sol,phi_0, _  = solve(r_min = r_min)
    _, sol_ref, phi_0_ref, _ =reference
    assert phi_0 == pytest.approx(phi_0_ref, abs = 1e-6)
    diff = np.abs(CubicSpline(R, sol)(R0) - CubicSpline(R, sol_ref)(R0))
    assert diff.max() <1e-6

@pytest.mark.slow
@pytest.mark.parametrize("n", [750, 1250, 1750])
def test_independence_of_N(reference, n):
    R, sol,phi_0, _  = solve(n = n)
    _, sol_ref, phi_0_ref, _ =reference
    assert phi_0 == pytest.approx(phi_0_ref, abs = 1e-6)
    diff = np.abs(CubicSpline(R, sol)(R0) - CubicSpline(R, sol_ref)(R0))
    assert diff.max() <1e-6



# %%
#Test for the action
lambdas = np.linspace(0.07, 0.2, 10)
Phis, Phi_0s = np.zeros((10, 1000)), np.zeros((10, 1000))
i=0
for l in lambdas:
    _, Phis[i, :], Phi_0s[i, :] = shooting(3, l, 0.01, 10, np.linspace(0.01, 10, 1000))
    print((i+1)*10)
    i+=1
# %%
def Action(phi, r_eval, lambdap):
    phi_cont = CubicSpline(r_eval, phi)
    Phi_prime_cont = phi_cont.derivative(n=1)
    Phi_prime = Phi_prime_cont(r_eval)
    plt.plot(r_eval, Phi_prime)
    Lagrangian = Phi_prime**2 /2 + 0.5 * phi**2 -phi**3/6 + lambdap*phi**4/24
    S = 4*np.pi*simpson(Lagrangian * r_eval**2, x=r_eval)
    print(S)
    return S
def fitting_function(x, A, B, C, D, E, F):
    xminus = 1/(1-x)
    f = A+ B*x + C*x**2+ D*xminus + E*xminus**2 + F*xminus**3
    return f
# %%
Actions = np.zeros(10)
i=0
for l in lambdas:
    Actions[i] = Action(Phis[i], np.linspace(0.01, 10, 1000), l)
    i+=1
plt.figure()
plt.semilogy(lambdas, Actions, label = 'Action from Shooting')
plt.ylabel(r'$S_3$')
plt.xlabel(r'$\lambda^\prime$')
plt.plot(lambdas, 9*fitting_function(3*lambdas,7.24, 5.68, 0,10.4,1.25,0 ), label = 'Reference' )  
plt.legend()



