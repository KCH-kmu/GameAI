"""Align this project's ML-Agents 4.1 recorder observations with future actions.

Agent.SendInfoToBrain copies StoredActions BEFORE requesting the next decision.
Thus record t contains obs[t], action[t-1]. Only BC loading is changed here.
Never connect different files/episodes or use an unfinished tail as a success.
"""
from copy import deepcopy
from mlagents.trainers.demo_loader import (
    load_demonstration, get_demo_files, make_demo_buffer,
)
from mlagents.trainers.buffer import AgentBuffer

def aligned_demo_to_buffer(path, sequence_length, expected_behavior_spec=None):
    result = AgentBuffer()
    spec = None
    for file in get_demo_files(path):
        file_spec, pairs, _ = load_demonstration(file)
        if spec is None:
            spec = file_spec
        expected = expected_behavior_spec or spec
        if file_spec.action_spec != expected.action_spec or [s.shape for s in file_spec.observation_specs] != [s.shape for s in expected.observation_specs]:
            raise ValueError('Demonstration observation/action spec mismatch')
        episode = []
        for pair in pairs:
            episode.append(pair)
            if not pair.agent_info.done:
                continue
            if pair.agent_info.reward > 4 and len(episode) > 1:
                aligned = deepcopy(episode)
                for i in range(len(aligned)-1):
                    aligned[i].action_info.CopyFrom(episode[i+1].action_info)
                buffer = make_demo_buffer(aligned, spec, sequence_length)
                for key, values in buffer.items():
                    result[key].extend(values)
            episode = []
    if result.num_experiences == 0:
        raise ValueError('No complete successful demonstrations')
    return spec, result
