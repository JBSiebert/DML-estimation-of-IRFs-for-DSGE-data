import numpy as np
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

def RCF_folds(data, k_folds = 7):
    n_obs = data.shape[0]
    index = np.arange(n_obs)
    split = np.array_split(index, k_folds)
    folds = {'k': np.arange(k_folds),
            'sample_id': [],
            'right_block': [],
            'left_block': [], 
            'out_sample': []}

    for i in range(k_folds):
        sample = split[i]
        left_block = []
        right_block = []
        if i < (k_folds-1)/2:
            right_block = np.concatenate(split[i+1:])
        if i == (k_folds-1)/2:
            left_block = np.concatenate(split[:i])
            right_block = np.concatenate(split[i+1:])
        if i >= k_folds/2:
            left_block = np.concatenate(split[:i])
        
        folds['sample_id'].append(sample)
        folds['right_block'].append(right_block)
        folds['left_block'].append(left_block)
        folds['out_sample'].append(np.concatenate([folds['left_block'][i], folds['right_block'][i]]))

    return folds


def two_lags_no_cont_x(x, y, d, horizons):
    max_lag = 2
    max_horizons = np.max(horizons)
    d_long = d[max_lag:-max_horizons]
    y_long = np.empty((d_long.shape[0], len(horizons)))
    x_long = np.hstack((x[max_lag-1:-max_horizons-1, :], 
                        x[max_lag-2:-max_horizons-2, :], 
                        d[max_lag-1:-max_horizons-1].reshape(-1, 1),
                        d[max_lag-2:-max_horizons-2].reshape(-1, 1),
                        y[max_lag-1:-max_horizons-1].reshape(-1, 1),
                        y[max_lag-2:-max_horizons-2].reshape(-1, 1)))
    
    y_long[:, 0] = y[max_lag:-max_horizons]

    for i in range(1, len(horizons)):
        start = max_lag + horizons[i]
        end = -(max_horizons-horizons[i])
        if end != 0:
            y_long[:, i] = y[start:end] 
        if end == 0:
            y_long[:, i] = y[start:]

    return x_long, y_long, d_long

def bias_in_percent(estimated_LP, true_LP):
    bias = (np.abs(estimated_LP-true_LP) / np.abs(true_LP)) * 100
    return bias


def reverse_residualizer(x_samp, y_samp,x_osamp, y_osamp, model):
    mod = clone(model)
    x_osamp_rev = np.flip(x_osamp, axis = 0)
    x_samp_rev = np.flip(x_samp, axis = 0)
    y_osamp_rev = np.flip(y_osamp)
    y_samp_rev = np.flip(y_samp)
    
    mod.fit(x_osamp_rev, y_osamp_rev)

    residuals = y_samp_rev - mod.predict(x_samp_rev)

    return residuals

def forward_residualizer(x_samp, y_samp,x_osamp, y_osamp, model):
    mod = clone(model)
    
    mod.fit(x_osamp, y_osamp)

    residuals = y_samp - mod.predict(x_samp)

    return residuals


def residuals_per_fold(x, y, folds, fold_no,model, params):
    grid = ParameterGrid(params)
    k_folds = len(folds['k'])
    samp = folds['sample_id'][fold_no]
    x_samp = x[samp, :]
    y_samp = y[samp]  

    if fold_no < (k_folds-1)/2:
        osamp = folds['right_block'][fold_no]
        x_osamp = x[osamp, :]
        y_osamp = y[osamp]
        residual_matrix = np.empty((len(samp), len(grid)))
        i = 0
        for entry in grid:
            mod = clone(model)
            mod = mod.set_params(**entry)
            residual_matrix[:, i] = reverse_residualizer(x_samp, y_samp, x_osamp, y_osamp, mod)
            i += 1
    
    if fold_no > (k_folds-1)/2:
        osamp = folds['left_block'][fold_no]
        x_osamp = x[osamp, :]
        y_osamp = y[osamp]
        residual_matrix = np.empty((len(samp), len(grid)))
        i = 0
        for entry in grid:
            mod = clone(model)
            mod = mod.set_params(**entry)
            residual_matrix[:, i] = forward_residualizer(x_samp, y_samp, x_osamp, y_osamp, mod)
            i += 1

    if fold_no == (k_folds-1)/2:
        right_osamp = folds['right_block'][fold_no]
        left_osamp = folds['left_block'][fold_no]
        x_right_osamp = x[right_osamp, :]
        x_left_osamp = x[left_osamp, :]
        y_right_osamp = y[right_osamp]
        y_left_osamp = y[left_osamp]
        residual_matrix = np.empty((len(samp), len(grid), 2))

        i = 0
        for entry in grid:
            mod = clone(model)
            mod = mod.set_params(**entry)
            residual_matrix[:, i, 0] = reverse_residualizer(x_samp, y_samp, x_right_osamp, y_right_osamp, mod)
            i += 1

        i = 0
        for entry in grid:
            mod = clone(model)
            mod = mod.set_params(**entry)
            residual_matrix[:, i, 1] = forward_residualizer(x_samp, y_samp, x_left_osamp, y_left_osamp, mod)
            i += 1

    return residual_matrix


def RCV(x, y, model, params, n_folds = 7):
    grid = ParameterGrid(params)
    folds = RCF_folds(x, n_folds)
    residuals_squared = np.empty((len(grid), n_folds))
    i = 0
    for entry in grid:
        mod = model.set_params(**entry)
        for fold in folds['k']:
            sample = folds['sample_id'][fold]
            x_samp = x[sample, :]
            y_samp = y[sample]

            if fold < (n_folds-1)/2:

                out_sample = folds['right_block'][fold]
                x_osamp = x[out_sample, :]
                y_osamp = y[out_sample]
                res = reverse_residualizer(x_samp, y_samp, x_osamp, y_osamp, mod)
                residuals_squared[i, fold] = np.sum(res**2)

            
            if fold == (n_folds-1)/2:
                out_sample = folds['right_block'][fold]
                x_osamp = x[out_sample, :]
                y_osamp = y[out_sample]
                res1 = reverse_residualizer(x_samp, y_samp, x_osamp, y_osamp, mod)
                
                out_sample = folds['left_block'][fold]
                x_osamp = x[out_sample, :]
                y_osamp = y[out_sample]
                res2 =  forward_residualizer(x_samp, y_samp, x_osamp, y_osamp, mod)

                residuals_squared[i, fold] = 0.5 * np.sum(res1**2) + 0.5 * np.sum(res2**2) 


            if fold > (n_folds-1)/2:
                out_sample = folds['left_block'][fold]
                x_osamp = x[out_sample, :]
                y_osamp = y[out_sample]

                res =  forward_residualizer(x_samp, y_samp, x_osamp, y_osamp, mod)
                residuals_squared[i, fold] = np.sum(res**2)
        i +=1
    errors = np.mean(residuals_squared, 1)
    min_MSFE_entry = grid[np.where(errors == np.min(errors))[0][0]]
    return min_MSFE_entry, errors

def ew_n_fold_cv_1model(x, y, model, params, n_folds = 10):
    grid_list = list(ParameterGrid(param_grid=params))
    n_obs = x.shape[0]
    index = np.arange(n_obs)
    split = np.array_split(index, n_folds)
    errors_y = np.empty(len(grid_list))
    j = 0
    for parameter_combination in grid_list:
        model.set_params(**parameter_combination)
        MSPE_y = np.empty(n_folds-1)
        i = 0
        for fold in split[1:]:
            x_samp = x[fold, :]
            y_samp = y[fold]
            x_osamp = x[:fold[0], :]
            y_osamp = y[:fold[0]]

            mod_y = clone(model)
            mod_y.fit(x_osamp, y_osamp)
            
            y_hat = mod_y.predict(x_samp)

            MSPE_y[i] = np.sum((y_hat - y_samp)**2)
            i +=1
        
        errors_y[j] = np.mean(MSPE_y)
        j +=1

        opt_y = grid_list[np.where(errors_y == min(errors_y))[0][0]]

    return opt_y, errors_y

def reverse_estimation_2models(x_samp, y_samp, d_samp, x_osamp, y_osamp, d_osamp, models):
    """
    Inputs: 
    x_samp : f times p data set of covariates with observations corresponding to the current fold
    y_samp : f times 1 data set of the outcome with observations corresponding to the current fold
    d_samp : f times 1 data set of the treatment with observations corresponding to the current fold
    x_osamp : less or equal to (n-f) times p data set of covariates with observations corresponding to the current right block out-of-fold  observations
    x_osamp : less or equal to (n-f) times 1 data set of the outcome with observations corresponding to the current right block out-of-fold  observations
    x_osamp : less or equal to (n-f) times 1 data set of the treatment with observations corresponding to the current right block out-of-fold observations
    model : list containing two ML models. The first model is used for estimating the outcome residuals, the second model for the treatment residuals.
    Outputs :
    theta : estimated treament effect for the current fold.
    """
    g_hat = clone(models[0])
    m_hat = clone(models[1])

    x_osamp_rev = np.flip(x_osamp, axis = 0)
    x_samp_rev = np.flip(x_samp, axis = 0)
    y_osamp_rev = np.flip(y_osamp)
    y_samp_rev = np.flip(y_samp)
    d_osamp_rev = np.flip(d_osamp)
    d_samp_rev = np.flip(d_samp)

    g_hat.fit(x_osamp_rev, y_osamp_rev)
    m_hat.fit(x_osamp_rev, d_osamp_rev)

    ry = y_samp_rev - g_hat.predict(x_samp_rev)
    rd = d_samp_rev - m_hat.predict(x_samp_rev)

    theta = np.mean(ry*rd)/np.mean(rd**2)

    res = ry - theta * rd
    se = np.sqrt((res.T@ res)/(len(rd)-1)) / np.sqrt(rd.T@rd)
    t_stat = np.abs(theta)/se

    return theta, t_stat


def forward_estimation_2models(x_samp, y_samp, d_samp, x_osamp, y_osamp, d_osamp, models):
    """
    Inputs: 
    x_samp : f times p data set of covariates with observations corresponding to the current fold
    y_samp : f times 1 data set of the outcome with observations corresponding to the current fold
    d_samp : f times 1 data set of the treatment with observations corresponding to the current fold
    x_osamp : less or equal to (n-f) times p data set of covariates with observations corresponding to the current left block out-of-fold  observations
    x_osamp : less or equal to (n-f) times 1 data set of the outcome with observations corresponding to the current left block out-of-fold  observations
    x_osamp : less or equal to (n-f) times 1 data set of the treatment with observations corresponding to the current left block out-of-fold observations
    model : list containing to ML models. The first model is used for estimating the outcome residuals, the second model for the treatment residuals.
    Outputs :
    theta : estimated treament effect for the current fold.
    """
    g_hat = clone(models[0])
    m_hat = clone(models[1])

    g_hat.fit(x_osamp, y_osamp)
    m_hat.fit(x_osamp, d_osamp)

    ry = y_samp - g_hat.predict(x_samp)
    rd = d_samp - m_hat.predict(x_samp)

    theta = np.mean(ry*rd)/np.mean(rd**2)

    res = ry - theta * rd
    se = np.sqrt((res.T@ res)/(len(rd)-1)) / np.sqrt(rd.T@rd)
    t_stat = np.abs(theta)/se

    return theta, t_stat

def RCF_estimation_2models(x, y, d, k_folds, models):
    """
    Inputs:
        x : T times p numpy array of covariates
        y : T times 1 numpy array of outcome
        d : T times 1 numpy array of treament
        k_folds : integer, number of folds to be used in the Reverse Cross Fitting estimation
        models : list of two ML models, the first one is used to estimate the outcome residuals, the second for the treament residuals.
    """
    thetas = np.empty(k_folds)
    t_stats = np.empty(k_folds)
    folds = RCF_folds(x, k_folds)
    for fold in folds['k']:
        sample = folds['sample_id'][fold]
        x_samp = x[sample, :]
        y_samp = y[sample]
        d_samp = d[sample]
        if fold < (k_folds-1)/2:
            out_sample = folds['right_block'][fold]
            x_osamp = x[out_sample, :]
            y_osamp = y[out_sample]
            d_osamp = d[out_sample]
            thetas[fold], t_stats[fold] = reverse_estimation_2models(x_samp, y_samp, d_samp, x_osamp, y_osamp, d_osamp, models)
        
        if fold == (k_folds-1)/2:
            out_sample = folds['right_block'][fold]
            x_osamp = x[out_sample, :]
            y_osamp = y[out_sample]
            d_osamp = d[out_sample]
            theta1, t_stat1 = reverse_estimation_2models(x_samp, y_samp, d_samp, x_osamp, y_osamp, d_osamp, models)
            
            out_sample = folds['left_block'][fold]
            x_osamp = x[out_sample, :]
            y_osamp = y[out_sample]
            d_osamp = d[out_sample]
            theta2, t_stat2 = forward_estimation_2models(x_samp, y_samp, d_samp, x_osamp, y_osamp, d_osamp, models)

            thetas[fold] = 0.5 * theta1 + 0.5 * theta2
            t_stats[fold] = 0.5 * t_stat1 + 0.5 * t_stat2

        if fold > (k_folds-1)/2:
            out_sample = folds['left_block'][fold]
            x_osamp = x[out_sample, :]
            y_osamp = y[out_sample]
            d_osamp = d[out_sample]

            thetas[fold], t_stats[fold] = forward_estimation_2models(x_samp, y_samp, d_samp, x_osamp, y_osamp, d_osamp, models)

    return np.mean(thetas), np.mean(t_stats)

def percentile_function(thetas, horizons = np.arange(21), upper_percentile = 95, lower_percentile = 5):
    upper = np.empty(len(horizons))
    lower = np.empty(len(horizons))
    if thetas.shape[1] > thetas.shape[0]:
        for hor in horizons:
            upper[hor] = np.percentile(thetas[hor, :], upper_percentile)
            lower[hor] = np.percentile(thetas[hor, :], lower_percentile)
    if thetas.shape[0] > thetas.shape[1]:
        for hor in horizons:
            upper[hor] = np.percentile(thetas[:, hor], upper_percentile)
            lower[hor] = np.percentile(thetas[:, hor], lower_percentile)
    return upper, lower
