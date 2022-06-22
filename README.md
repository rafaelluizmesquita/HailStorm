# HailStorm
This is the repository to gather the simulations for the Hail Storm campaign.

# Dependencies:

One must successfully load the following modules:

- pyglow
- numpy
- matplotlib
- ...

# Assumptions and Restrictions:

- Spheres to be released in pairs of two (with different area to mass ratio) to conserve angular momentum of the rocket;
- A pair of spheres with two different area to mass ratio (A/m) experience the same atmosphere on the way down;
- The density always increases with decreasing altitude;
- The vertical wind should be fairly small (~5 m/s max);
- ???

# To do list:

- Get target function from Wu written up (equation 7);
- Write optimization function for the equation above (we're assuming T(h) comes from MSIS a priori) (the "proportional relationship replaces wx and wy in the function") (results in \rho and w_z);
- Use "proportional relationship" to find w_x and w_y.
