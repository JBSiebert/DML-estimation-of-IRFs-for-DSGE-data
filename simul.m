Start = tic;
for i = 0:999
    
    dynare scaled_rich_model.mod;
    
    data_endo = oo_.endo_simul;
    
    sim_data = transpose(data_endo);
    writematrix(sim_data,string("sims/unit_scaled_rich_sim_data_" + i + ".csv"));
    elapsed = toc(Start);                      
    fprintf('Iter %d: elapsed = %.3f s\n', i, elapsed);
  
end