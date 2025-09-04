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
from torch.distributions import Normal,Independent
from typing import Callable, Optional, Union, Tuple, Sequence
from torch.autograd import grad  # Import the gradient function
import torch.distributions as dist
import time
from torch.nn.utils import clip_grad_norm_

def weights_init_(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=1)
        torch.nn.init.constant_(m.bias, 0)
def safe_arctanh(x, epsilon=1e-6):
    # 将x裁剪到(-1+eps, 1-eps)范围内
    x = torch.clamp(x, -1.0 + epsilon, 1.0 - epsilon)
    # 计算arctanh
    return torch.atanh(x)

   
# define a policy flow v(s, t; \theta)
class Policy_flow(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_dim, steps,action_space=None):
        super(Policy_flow, self).__init__()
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
        
        #action = torch.clamp(action,-1.0,1.0)
        action = torch.tanh(action)
        action = action * self.action_scale + self.action_bias
        return action,0, action

    def stable_langevin_sampling(
        self,
        q_function: nn.Module,
        state: torch.Tensor,
        initial_action: torch.Tensor,
        lr: float,
        noise_scale: float,
        grad_clip_norm: float = 1.0,
        num_steps=10,
    ) -> torch.Tensor:
        """
        Args:
            q_function (nn.Module): Q函数模型，输入为 (state, action)，输出为 Q-value。
            state (torch.Tensor): 当前的状态，维度为 [batch_size, state_dim]。
            initial_action (torch.Tensor): 采样的初始动作，维度为 [batch_size, action_dim]。
            num_steps (int): 郎之万采样的迭代步数。
            lr (float): 在无界空间中采样的步长（学习率）。
            noise_scale (float): 注入的高斯噪声的标准差。
            grad_clip_norm (float): 梯度裁剪的范数上限。

        Returns:
            torch.Tensor: 经过 num_steps 步采样后得到的、位于[-1, 1]范围内的动作。
        """

        z = safe_arctanh(initial_action).clone().detach().requires_grad_(True)

        for _ in range(num_steps):
            action = torch.tanh(z)


            q_value = q_function(state, action)
            q_value.sum().backward()


            if z.grad is not None:
                clip_grad_norm_(z.grad, grad_clip_norm)

                with torch.no_grad():
                    gradient_ascent = lr * z.grad
                    noise = torch.randn_like(z) * noise_scale
                    z.data += gradient_ascent + noise
                z.grad.zero_()


        final_action = torch.tanh(z)
        
        return final_action.detach()