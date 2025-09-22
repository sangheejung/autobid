import numpy as np
import gurobipy as gp
from gurobipy import GRB
import time
from datetime import datetime
import pandas as pd

def solve_large_lp(B, C, v, c, time_limit=None, print_interval=10):
    """
    Solve the linear program with detailed timing information
    
    Parameters:
    B: float - coefficient in objective (budget)
    C: float - coefficient in constraints (CPA constraint)
    v: array-like - values v_i (pValue)
    c: array-like - values c_i (leastWinningCost)
    time_limit: float - time limit in seconds (None for no limit)
    print_interval: float - how often to print progress (in seconds)
    
    Returns:
    dict containing optimal values and timing information
    """
    n = len(v)
    
    # Start timing
    start_time = time.time()
    last_print_time = start_time
    
    print(f"Starting optimization at {datetime.now().strftime('%H:%M:%S')}")
    print(f"Problem size: {n} constraints")
    
    # Create model
    model = gp.Model("LargeLP")
    
    # Setup timing callback
    def callback(model, where):
        if where == GRB.Callback.MIP:
            current_time = time.time()
            elapsed = current_time - start_time
            
            # Check if we should print progress
            if current_time - model._last_print_time >= print_interval:
                obj = model.cbGet(GRB.Callback.MIP_OBJBST)
                gap = model.cbGet(GRB.Callback.MIP_OBJBST_GLOBAL)
                
                print(f"Time: {elapsed:.2f}s | "
                      f"Objective: {obj:.6f} | "
                      f"Gap: {gap:.6f}")
                model._last_print_time = current_time
    
    # Store the last print time in the model
    model._last_print_time = start_time
    
    # Set parameters
    if time_limit:
        model.setParam('TimeLimit', time_limit)
    model.setParam('OutputFlag', 1)  # Enable some output for progress monitoring
    
    # Record variable creation time
    var_start = time.time()
    
    # Add variables
    alpha = model.addVar(name="alpha", lb=0.0)
    beta = model.addVar(name="beta", lb=0.0)
    r = model.addVars(n, name="r", lb=0.0)
    
    var_time = time.time() - var_start
    print(f"Variable creation time: {var_time:.2f}s")
    
    # Record objective setup time
    obj_start = time.time()
    model.setObjective(B * alpha + gp.quicksum(r[i] for i in range(n)), GRB.MINIMIZE)
    obj_time = time.time() - obj_start
    print(f"Objective setup time: {obj_time:.2f}s")
    
    # Record constraint creation time
    const_start = time.time()
    
    # Add constraints with progress tracking
    const_count = 0
    const_update_interval = max(1, n // 10)  # Update progress every 10%
    
    for i in range(n):
        model.addConstr(
            c[i] * alpha + (c[i] - C * v[i]) * beta + r[i] >= v[i],
            name=f"const_{i}"
        )
        
        const_count += 1
        if const_count % const_update_interval == 0:
            print(f"Added {const_count}/{n} constraints "
                  f"({100.0 * const_count/n:.1f}%) "
                  f"Time: {time.time() - const_start:.2f}s")
    
    const_time = time.time() - const_start
    print(f"Constraint creation time: {const_time:.2f}s")
    
    # Solve with timing callback
    solve_start = time.time()
    model.optimize(callback)
    solve_time = time.time() - solve_start
    
    total_time = time.time() - start_time
    
    # Prepare result dictionary
    timing_info = {
        'variable_creation': var_time,
        'objective_setup': obj_time,
        'constraint_creation': const_time,
        'solve_time': solve_time,
        'total_time': total_time
    }
    
    if model.status == GRB.OPTIMAL:
        solution = {
            'alpha': alpha.X,
            'beta': beta.X,
            'r': np.array([r[i].X for i in range(n)]),
            'objective_value': model.objVal,
            'timing': timing_info,
            'status': 'optimal'
        }
    else:
        solution = {
            'status': 'not_optimal',
            'timing': timing_info
        }
    
    # Print final summary
    print("\nOptimization complete!")
    print(f"Total time: {total_time:.2f}s")
    print(f"Final status: {model.status}")
    if model.status == GRB.OPTIMAL:
        print(f"Objective value: {model.objVal:.6f}")
    
    return solution

def load_data(train_data, targetslot):
    train_data.drop(["remainingBudget","pValueSigma", "xi", "cost", "isExposed", "conversionAction", "isEnd"], axis=1, inplace = True)
    train_data["cost_ci"] = 0.0
    lst = []
    for t, group_t in train_data.groupby(by="timeStepIndex") :
        sub_lst = []
        
        for p_t, p_group_t in group_t.groupby(by="pvIndex") :
            third_price = p_group_t.loc[p_group_t["adSlot"] == targetslot, "bid"].values[0]
            if targetslot==3:
                least_price = p_group_t.loc[p_group_t["adSlot"] == targetslot, "leastWinningCost"].values[0]
            else:
                least_price = p_group_t.loc[p_group_t["adSlot"] == targetslot+1, "bid"].values[0]

            p_group_t["cost_ci"] = p_group_t["bid"].apply(lambda x: least_price if x > least_price else third_price)

            
            sub_lst.append(p_group_t)
#             sub_lst.append(p_group_t[p_group_t["advertiserNumber"]==advertiserNumber])
            
        lst.append(pd.concat(sub_lst))
        
#         print("time step : ", t)
#         print(lst[-1])

    
    data = pd.concat(lst)
    data.drop(["adSlot", "leastWinningCost"], axis=1, inplace = True)

    return data

start_per, end_per=13,20
periods=list(range(start_per,end_per+1))
targetslot=1
for period in periods:
    per_frame=pd.DataFrame(columns=["period","advertiserNumber","category","budget","CPAConstraint","targetSlot","alpha","beta"])
    per_data=pd.read_csv("bigtechsnu/data/traffic/period-"+str(period)+'.csv') # CHANGE PATH
    cost_data=load_data(per_data, targetslot)
    print("LOAD FINISHED")
    for adv in range(48):
        adv_data=cost_data[cost_data.advertiserNumber==adv]
        print("START",period, adv,"****************************")
        # Your provided code for running the optimization
        n = len(adv_data)
        B = adv_data.budget.mean()
        C = adv_data.CPAConstraint.mean()
        v = adv_data['pValue'].to_numpy()
        c = adv_data['cost_ci'].to_numpy()
        
        cat=adv_data.advertiserCategoryIndex.mean()
        
        # Solve with timing information
        solution = solve_large_lp(B, C, v, c, time_limit=3600, print_interval=30)
        row=[period,adv,cat,B,C,targetslot,solution['alpha'],solution['beta']]
        per_frame.loc[len(per_frame)]=row
        print(row)
    per_frame.to_csv(f"solution{targetslot}-{str(period)}.csv", index=False) # SAVE AT CURRENT DIRECTORY