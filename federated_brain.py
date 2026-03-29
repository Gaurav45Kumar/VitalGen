import torch
import copy

class GlobalMedicalBrain:
    def __init__(self, master_model):
        # The shared "Global Model" that stays in the cloud
        self.master_model = master_model
        self.hospital_updates = []

    def collect_update(self, hospital_model):
        """A. Collects shared model weights ONLY (No patient data)"""
        # [cite: 8, 121, 370]
        self.hospital_updates.append(copy.deepcopy(hospital_model.state_dict()))

    def aggregate_intelligence(self):
        """B. Federated Averaging: Merges global medical knowledge"""
        # 
        if not self.hospital_updates: return
        
        worker_state_dicts = self.hospital_updates
        fed_state_dict = copy.deepcopy(worker_state_dicts[0])

        for key in fed_state_dict:
            for i in range(1, len(worker_state_dicts)):
                fed_state_dict[key] += worker_state_dicts[i][key]
            fed_state_dict[key] = fed_state_dict[key] / len(worker_state_dicts)
        
        self.master_model.load_state_dict(fed_state_dict)
        self.hospital_updates = [] # Reset for next round
        return self.master_model