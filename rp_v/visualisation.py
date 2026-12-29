"""Publication-oriented trajectory plots without global style changes."""
def plot_trajectories(results, *, ax=None, compartment='I'):
    import matplotlib.pyplot as plt
    if compartment not in ('S','I','R','Z'): raise ValueError('Unknown compartment')
    if ax is None: _,ax=plt.subplots(figsize=(7,4))
    for name,result in results.items(): ax.plot(result['t'],result[compartment],label=name)
    ax.set(xlabel='Time',ylabel={'S':'Susceptible fraction','I':'Infected fraction','R':'Recovered / immune fraction','Z':'Cumulative infection fraction'}[compartment]); ax.legend(); return ax
