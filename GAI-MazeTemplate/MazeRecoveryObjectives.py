"""Teacher-state surrogates only: never interpret them as simulated progress."""
import numpy as np
import torch

def recovery_terms(predicted, target, files, episodes, rows, phases, window=5):
    """Equal episode/phase weighting, plus separate guards for every phase.

    Direction and speed cannot offset each other. Temporal bias uses only genuine
    consecutive source rows from one episode; it is NOT a dynamics rollout loss.
    """
    terms=[];labels=[]
    for file,episode in sorted(set(zip(files.tolist(),episodes.tolist()))):
        for phase in [1,2]:
            ix=np.flatnonzero((files==file)&(episodes==episode)&(phases==phase))
            if not len(ix):continue
            ix=ix[np.argsort(rows[ix])]
            p,t=predicted[ix],target[ix];speed=t.norm(dim=1)
            unit=t/speed[:,None].clamp_min(1e-6)
            # Penalizes backward/sideways commands while allowing correct speed.
            direction=(p-(p*unit).sum(1,keepdim=True)*unit).square().sum(1)+torch.relu(-(p*unit).sum(1)).square()
            direction=torch.where(speed>.05,direction,(p-t).square().sum(1))
            values=[(p-t).square().sum(1).mean(),direction.mean(),(p.norm(dim=1)-speed).square().mean()]
            names=['action','direction','speed']
            windows=[]
            for i in range(len(ix)-window+1):
                if np.all(np.diff(rows[ix[i:i+window]])==1):
                    windows.append((p[i:i+window]-t[i:i+window]).mean(0).square().sum())
            if windows:values.append(torch.stack(windows).mean());names.append('persistent_action_bias')
            terms.extend(values);labels.extend((int(file),int(episode),phase,n) for n in names)
    if not terms:raise ValueError('Missing recovery sequence evidence')
    return torch.stack(terms),labels

def recovery_objective(values,labels):
    # Every episode gets equal weight even if some phases lack complete windows.
    episode_losses=[]
    for key in sorted(set(x[:2] for x in labels)):
        phase_losses=[]
        for phase in [1,2]:
            ix=[i for i,x in enumerate(labels) if x[:3]==(*key,phase)]
            if ix:phase_losses.append(values[ix].mean())
        episode_losses.append(torch.stack(phase_losses).mean())
    return torch.stack(episode_losses).mean()
