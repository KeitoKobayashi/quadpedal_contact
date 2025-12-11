import torch
import torch.nn as nn

class ActorModel(nn.Module):
    
    def __init__(self, actor_obs_size, critic_obs_size, act_size, actor_hidden_layers, critic_hidden_layers):
        super().__init__()
        
        # actor network
        self.actor = nn.Sequential(
            nn.Linear(actor_obs_size, actor_hidden_layers[0]),
            nn.ELU(),
            nn.Linear(actor_hidden_layers[0], actor_hidden_layers[1]),
            nn.ELU(),
            nn.Linear(actor_hidden_layers[1], actor_hidden_layers[2]),
            nn.ELU(),
            nn.Linear(actor_hidden_layers[2], act_size),
            nn.Tanh()  
        )

        self.critic = nn.Sequential(
            nn.Linear(critic_obs_size, critic_hidden_layers[0]),
            nn.ELU(),
            nn.Linear(critic_hidden_layers[0], critic_hidden_layers[1]),
            nn.ELU(),
            nn.Linear(critic_hidden_layers[1], critic_hidden_layers[2]),
            nn.ELU(),
            nn.Linear(critic_hidden_layers[2], 1),
            nn.Tanh()  
        )

        self.std = nn.Parameter(torch.ones(act_size) * 0.1)
       

    def get_action(self, obs):
        return self.actor(obs)