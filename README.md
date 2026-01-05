# This repository includes the code used to generate the results discussed in the master thesis ``Debiased Machine Learning Estimation of Impulse Response Functions to Monetary Policy Shockswithin a DSGE Framework":

The repo contains the following files:

- The file `predictionErrors.ipynb` contains code to compute the MSFE for the reduced form predictive equations of a DML-LP.
The MSFE can be either computed through an expanding window approach or 
a reverse cross validation procedure, based on reverse cross fitting (Ciganovic, D’Amario, and Tancioni (2025)).

- The file `DML_Residuals.ipynb` contains code to compute the residuals for every fold from a 7-fold RCF DML-LP. It also contains code to compute the 
estimated thetas and t-stats.

- The file `analysis.ipynb` contains the code to compute the mean value, mean bias, 
confidence intervals and standard deviations.

- The file `function_repository.py` contains custom functions used to implement 
the various estimations and procedures in the previous files.

- The file `scaled_rich_model.mod` is the modified Dynare mod file I used to stochastically simulate the data. It is based on Johannes Pfeiffer's version of Smets and Wouters (2007) mod file available under: https://github.com/JohannesPfeifer/DSGE_mod/blob/master/Smets_Wouters_2007/Smets_Wouters_2007_45.mod

- The file `simul.m` contains the MATLAB code generating the simulations.