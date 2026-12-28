"""Check the angular harmonics, radial weights and four cusp integrals."""
from fractions import Fraction
from math import factorial
import mpmath as mp

mp.mp.dps = 50
weights = [Fraction(4*factorial(j + 1)**2, factorial(j)*factorial(j+4))
           for j in range(5)]
assert sum(weights) == Fraction(15, 28)

# Average the complex exponential over rotations and the unwarped phase.
for eps in (mp.mpf("0.2"), mp.mpf(1), mp.mpf("2.5")):
    for L in (4, 8, 12):
        for m in (4, L, 2*L):
            rotation = sum(mp.expjpi(2*mp.mpf(j)*m/L) for j in range(L))/L
            a = mp.quad(lambda t: mp.cos(m*(t+eps*mp.sin(t))),
                        [0, mp.pi/2, mp.pi])/mp.pi
            target = mp.besselj(m, m*eps) if m % L == 0 else 0
            assert abs(rotation*a-target) < mp.mpf("1e-40")

# Substitute w = exp(t) and truncate both tails far from the origin.
# Extra precision prevents cancellation of the linear terms for large t.
with mp.workdps(100):
    def terms(z):
        ell = mp.log1p(z)
        return ((1+z)*ell-z, z-ell, (mp.sqrt(1+z)-1)**2, (1+z)*ell**2)

    for i, exact in enumerate((2*mp.pi, mp.pi, 2, 4*mp.pi*(1+2*mp.log(2)))):
        value = mp.quad(lambda t: mp.exp(t)*terms(mp.exp(-2*t/3))[i],
                        [-180, -30, 0, 30, 180])
        assert abs(value-exact) < mp.mpf("1e-19")
        print(i, mp.nstr(value, 20))
print("Harmonics, radial weights and cusp integrals passed.")
