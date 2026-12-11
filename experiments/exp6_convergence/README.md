# Exp 6 — Convergence of K-Means with Hellinger

**Status: Out of scope — Zhang (2017) Ch. 10 is a proof without empirical results**

Zhang (2017), Ch. 10, argues that K-Means with the Hellinger distance converges
to a local minimum (via the partial-optimality result of Selim and Ismail); it
reports no experiments, so there is nothing to replicate.

Note: Zhang (2017), eqs. 10.11–10.13 (pp. 56–57), drop a factor 2 in the
derivative (so z is multiplied by 4) and omit `sum(z) = 1`. The correct
Hellinger centroid, and an opt-in diagnostic that tests both centroids, are in
the exp5 README (`../exp5_poisson_hellinger/README.md`).
