# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.nn.utils import clip_grad_norm_

# Initialize  weights
def weights_init_(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=1)
        torch.nn.init.constant_(m.bias, 0)
def safe_arctanh(x, epsilon=1e-6):
    # 将x裁剪到(-1+eps, 1-eps)范围内
    x = torch.clamp(x, -1.0 + epsilon, 1.0 - epsilon)
    # 计算arctanh
    return torch.atanh(x)

class ValueNetwork(nn.Module):
    def __init__(self, num_inputs, hidden_dim):
        super(ValueNetwork, self).__init__()

        self.v_input = nn.Linear(num_inputs, hidden_dim)
        self.block = create_value_block(hidden_dim)
        self.v_output = nn.Linear(hidden_dim, 1)

        self.apply(weights_init_)

    def forward(self, state):
        x = self.v_input(state)
        x = self.block(x)
        x = self.v_output(x)
        return x

class ScoreNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_dim):
        super(ScoreNetwork, self).__init__()
        
        self.input = nn.Linear(num_inputs + num_actions, hidden_dim)  # add time embedding, now, time_embedding = time
        self.block = create_score_block(hidden_dim)
        self.output = nn.Linear(hidden_dim, num_actions)
        self.apply(weights_init_)

        
    def forward(self, state, action):
        x = torch.cat([state, action], 1)
        x = self.input(x)
        x = self.block(x)
        x = self.output(x)
        return x
class QNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_dim):
        super(QNetwork, self).__init__()
        
        # Q1
        self.Q1_input = nn.Linear(num_inputs + num_actions, hidden_dim)
        self.Q1_block = create_value_block(hidden_dim)
        self.Q1_output = nn.Linear(hidden_dim,1)
        
        # Q2
        self.Q2_input = nn.Linear(num_inputs + num_actions, hidden_dim)
        self.Q2_block = create_value_block(hidden_dim)
        self.Q2_output = nn.Linear(hidden_dim,1)
        self.apply(weights_init_)

    def forward(self, state, action):

        
        x = torch.cat([state, action], dim=-1)
        # Q1_value
        x1 = self.Q1_input(x)
        x1 = self.Q1_block(x1)
        q_value_1 = self.Q1_output(x1)
        # Q2_value
        x2 = self.Q2_input(x)
        x2 = self.Q2_block(x2)
        q_value_2 = self.Q2_output(x2)    
        return q_value_1, q_value_2

    def cal_grad(self, state, action):

        x = torch.cat([state, action], dim=-1)
        # Q1_value
        x1 = self.Q1_input(x)
        x1 = self.Q1_block(x1)
        q_value_1 = self.Q1_output(x1)
        # Q2_value
        x2 = self.Q2_input(x)
        x2 = self.Q2_block(x2)
        q_value_2 = self.Q2_output(x2)    
        value = (q_value_1 + q_value_2)/2
        score = torch.autograd.grad(value.sum(), action, create_graph=False)[0]
        return q_value_1, q_value_2, score


class Policy_flow(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_dim, steps, action_space=None):
        super(Policy_flow, self).__init__()
        # self.q_net = q_net
        self.num_inputs = num_inputs
        self.num_actions = num_actions
        self.linear1 = nn.Linear(num_inputs + num_actions + 1, hidden_dim)  # add time embedding, now, time_embedding = time
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.LayerNorm = nn.LayerNorm(hidden_dim)
        self.LayerNorm2 = nn.LayerNorm(hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, num_actions)
        self.steps = steps  # num of steps
        self.device = torch.device(f"cuda:0")
        self.apply(weights_init_)
         
        # action rescaling
        if action_space is None:
            self.action_scale = torch.tensor(1.)
            self.action_bias = torch.tensor(0.)
        else:
            self.action_scale = torch.FloatTensor(
                (action_space.high - action_space.low) / 2.).cuda()
            self.action_bias = torch.FloatTensor(
                (action_space.high + action_space.low) / 2.).cuda()
            
    def forward(self, state, action_0, time):
        x = torch.cat([state, action_0, time], 1)
        x = self.linear1(x)
        x = self.LayerNorm(x)
        x = F.elu(x)
        x = self.linear2(x)
        x = self.LayerNorm2(x)
        x = F.elu(x)
        x = self.linear3(x)
        return x
    

    def step(self, state, action,  time_start, time_end):
        """
        Integrate the velocity field from time_start to time_end using midpoint method
        """
        velocity_start = self.forward(state, action, time_start)
        intermediate_state = action + velocity_start * (time_end - time_start)/2
        
        velocity_mid = self.forward(state, intermediate_state, time_start + (time_end - time_start)/2)
        action_t = action + velocity_mid * (time_end - time_start)

        return action_t
    

    @torch.compile
    def sample(self, state):
        # sampel an action from the nomarl, mean = 0, std = 1
        time_start = torch.zeros(state.shape[0], 1, device = self.device)
        time_step = 1.0 / self.steps  # Assuming we go from t=0 to t=1 in `steps` steps
        action = torch.normal(0, 1, size=(state.shape[0], self.num_actions),device = self.device)
        action = torch.clamp(action,-1.0,1.0)

        for i in range(self.steps):
            time_end = time_start + time_step
            action = self.step(state, action, time_start, time_end)
            time_start = time_end
        # action = stable_langevin_sampling(self.q_net, state, action, lr=0.01, noise_scale=0.1, grad_clip_norm=1.0)    
        # action = torch.clamp(action,-1.0,1.0)
        action = torch.tanh(action)
        action = action * self.action_scale + self.action_bias
        return action,0, action

    @torch.compile    
    def sample_env(self, state):
        # sampel an action from the nomarl, mean = 0, std = 1
        time_start = torch.zeros(state.shape[0], 1, device=self.device)
        time_step = 1.0 / self.steps  # Assuming we go from t=0 to t=1 in `steps` steps
        action = torch.normal(0, 1, size=(state.shape[0], self.num_actions),device=self.device)
        action = torch.clamp(action,-1.0,1.0)
        
        for i in range(self.steps):
            time_end = time_start + time_step
            action = self.step(state, action, time_start, time_end)
            time_start = time_end
        # action = stable_langevin_sampling(self.q_net, state, action, lr=0.01, noise_scale=0.1, grad_clip_norm=1.0
                                        #   )
        #action = torch.clamp(action,-1.0,1.0)
        action = torch.tanh(action)
        action = action * self.action_scale + self.action_bias
        return action,0, action

class EM_Policy(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_dim, steps, lang_steps, action_space=None):
        super(EM_Policy, self).__init__()
        self.num_inputs = num_inputs
        self.num_actions = num_actions
        self.linear1 = nn.Linear(num_inputs + num_actions + 1, hidden_dim)  # add time embedding, now, time_embedding = time
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.LayerNorm = nn.LayerNorm(hidden_dim)
        self.LayerNorm2 = nn.LayerNorm(hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, num_actions)
        self.steps = steps  # num of steps
        self.lang_steps = lang_steps
        self.device = torch.device(f"cuda:0")
        self.apply(weights_init_)
         
        # action rescaling
        if action_space is None:
            self.action_scale = torch.tensor(1.)
            self.action_bias = torch.tensor(0.)
        else:
            self.action_scale = torch.FloatTensor(
                (action_space.high - action_space.low) / 2.).cuda()
            self.action_bias = torch.FloatTensor(
                (action_space.high + action_space.low) / 2.).cuda()
            
    def forward(self, state, action_0, time):
        x = torch.cat([state, action_0, time], 1)
        x = self.linear1(x)
        x = self.LayerNorm(x)
        x = F.elu(x)
        x = self.linear2(x)
        x = self.LayerNorm2(x)
        # x = F.elu(x)
        x =  torch.sin(x)
        x = self.linear3(x)
        return x
    

    def step(self, state, action,  time_start, time_end):
        """
        Integrate the velocity field from time_start to time_end using midpoint method
        """
        velocity_start = self.forward(state, action, time_start)
        intermediate_state = action + velocity_start * (time_end - time_start)/2
        
        velocity_mid = self.forward(state, intermediate_state, time_start + (time_end - time_start)/2)
        action_t = action + velocity_mid * (time_end - time_start)

        return action_t
    

    @torch.compile
    def sample(self, state):
        # sampel an action from the nomarl, mean = 0, std = 1
        time_start = torch.zeros(state.shape[0], 1, device = self.device)
        time_step = 1.0 / self.steps  # Assuming we go from t=0 to t=1 in `steps` steps
        action = torch.normal(0, 1, size=(state.shape[0], self.num_actions),device = self.device)
        action = torch.clamp(action,-1.0,1.0)

        for i in range(self.steps):
            time_end = time_start + time_step
            action = self.step(state, action, time_start, time_end)
            time_start = time_end
        # action = self.stable_langevin_sampling(self.q_network, state, action, lr=0.01, noise_scale=0.1, grad_clip_norm=1.0)
        # action = torch.clamp(action,-1.0,1.0)
        action = torch.tanh(action)
        action = action * self.action_scale + self.action_bias
        return action,0, action

    @torch.compile    
    def sample_env(self, state):
        # sampel an action from the nomarl, mean = 0, std = 1
        time_start = torch.zeros(state.shape[0], 1, device=self.device)
        time_step = 1.0 / self.steps  # Assuming we go from t=0 to t=1 in `steps` steps
        action = torch.normal(0, 1, size=(state.shape[0], self.num_actions),device=self.device)
        action = torch.clamp(action,-1.0,1.0)
        
        for i in range(self.steps):
            time_end = time_start + time_step
            action = self.step(state, action, time_start, time_end)
            time_start = time_end
        # action = self.stable_langevin_sampling(self.q_network, state, action, lr=0.01, noise_scale=0.1, grad_clip_norm=1.0)
        #action = torch.clamp(action,-1.0,1.0)
        # action = torch.tanh(action)
        # action = action * self.action_scale + self.action_bias
        return action,0, action
    
    
def create_score_block(hidden_dim):
    return nn.Sequential(
    nn.LayerNorm(hidden_dim),
    nn.Linear(hidden_dim, 2*hidden_dim),
    nn.LayerNorm(2*hidden_dim),
    nn.GELU(),
    nn.Linear(2*hidden_dim, 4*hidden_dim),  
    nn.LayerNorm(4*hidden_dim),
    nn.GELU(),
    nn.Linear(4*hidden_dim, hidden_dim),
    nn.LayerNorm(hidden_dim),
    )

def create_value_block(hidden_dim):
    return nn.Sequential(
    nn.LayerNorm(hidden_dim),
    nn.Linear(hidden_dim, hidden_dim),
    nn.LayerNorm(hidden_dim),
    nn.GELU(),
    nn.Linear(hidden_dim, hidden_dim),  
    nn.LayerNorm(hidden_dim),
    nn.GELU(),
    nn.Linear(hidden_dim, hidden_dim),
    nn.LayerNorm(hidden_dim),
    )
