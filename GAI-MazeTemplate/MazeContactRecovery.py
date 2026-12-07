"""Teacher-verified contact separation targets, never runtime action overrides."""
import numpy as np
import torch
NORMAL_KEY='maze_recovery_contact_normal'
ACTIVE_KEY='maze_recovery_contact_active'

def contact_targets(rows,enabled):
    normals=np.zeros((len(rows),2),np.float32);active=np.zeros(len(rows),np.float32)
    if not enabled or not rows:return normals,active
    for i,row in enumerate(rows):
        if row['t']-rows[0]['t']>2 or row.get('contactAge',999)>.21:continue
        if np.linalg.norm(np.asarray(row['velocity'])[[0,2]])>=.3:continue
        candidates=[]
        for c in row['contacts']:
            n=np.asarray(c['normal'],float)[[0,2]];length=np.linalg.norm(n)
            if length>.5:
                n=n/length
                if np.dot(row['action'],n)>.05:candidates.append(n)
        if candidates:
            # Select the face with the strongest verified outward teacher command.
            n=max(candidates,key=lambda x:float(np.dot(row['action'],x)))
            normals[i]=n;active[i]=1
    return normals,active

def separation_loss(predicted,target,normals):
    """Penalize insufficient signed outward command at verified contact states.

    Existing full-action/speed/segment/anchor guards remain in force, so this
    term cannot authorize arbitrary outward speed or bypass floor protection.
    """
    desired=(target*normals).sum(1)
    return torch.relu(desired-(predicted*normals).sum(1)).square().mean()
