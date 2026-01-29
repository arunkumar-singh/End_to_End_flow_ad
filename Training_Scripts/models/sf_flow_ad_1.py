

import numpy as np
import torch
import torch.nn as nn 
import torch.nn.functional as F

# Reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.set_default_dtype(torch.float32)

# GPU Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



class PointNet(nn.Module):
	def __init__(self, inp_channel, emb_dims, output_channels=20):
		super(PointNet, self).__init__()
		self.conv1 = nn.Conv1d(inp_channel, 64, kernel_size=1, bias=False) # input_channel = 3
		self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
		self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
		self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
		self.conv5 = nn.Conv1d(128, emb_dims, kernel_size=1, bias=False)
		self.bn1 = nn.BatchNorm1d(64)
		self.bn2 = nn.BatchNorm1d(64)
		self.bn3 = nn.BatchNorm1d(64)
		self.bn4 = nn.BatchNorm1d(128)
		self.bn5 = nn.BatchNorm1d(emb_dims)
		self.linear1 = nn.Linear(emb_dims, 256, bias=False)
		self.bn6 = nn.BatchNorm1d(256)
		self.dp1 = nn.Dropout()
		self.linear2 = nn.Linear(256, output_channels)
	
	def forward(self, x):
		x = F.relu(self.bn1(self.conv1(x)))
		x = F.relu(self.bn2(self.conv2(x)))
		x = F.relu(self.bn3(self.conv3(x)))
		x = F.relu(self.bn4(self.conv4(x)))
		x = F.relu(self.bn5(self.conv5(x)))
		x = F.adaptive_max_pool1d(x, 1).squeeze(dim=-1)
		x = F.relu(self.bn6(self.linear1(x)))
		x = self.dp1(x)
		x = self.linear2(x)
		return x




class CNNTrajectoryEmbedder(nn.Module):
	"""
	A 1D CNN for embedding trajectories into a fixed-size vector.

	This network is designed to process trajectories where each trajectory is
	an m x n array. It treats 'm' as the number of channels (features) and
	'n' as the sequence length (time).

	The architecture consists of a series of convolutional blocks followed by
	global average pooling and a final MLP head.
	"""
	def __init__(self,
				 in_channels: int,
				 embedding_dim: int,
				 channel_list: list = [64, 128, 256],
				 kernel_size: int = 3,
				 use_pooling: bool = True):
		"""
		Initializes the CNNTrajectoryEmbedder.

		Args:
			in_channels (int): The number of features in the input trajectory (m).
			embedding_dim (int): The dimension of the final output embedding.
			channel_list (list): A list of integers specifying the number of
								 output channels for each convolutional block.
								 The length of the list determines the depth.
			kernel_size (int): The size of the convolutional kernel.
			use_pooling (bool): If True, adds a MaxPool1d layer after each
								convolutional block to downsample the sequence.
		"""
		super().__init__()
		
		layers = []
		current_channels = in_channels

		# --- 1. Convolutional Backbone ---
		for out_channels in channel_list:
			block = []
			block.append(nn.Conv1d(in_channels=current_channels,
								   out_channels=out_channels,
								   kernel_size=kernel_size,
								   padding='same')) # 'same' padding keeps length constant
			block.append(nn.BatchNorm1d(out_channels))
			block.append(nn.SiLU()) # SiLU (Swish) is a modern, effective activation
			
			if use_pooling:
				# Downsample the time dimension by a factor of 2
				block.append(nn.MaxPool1d(kernel_size=2, stride=2))
			
			layers.append(nn.Sequential(*block))
			current_channels = out_channels

		self.conv_backbone = nn.Sequential(*layers)

		# --- 2. Global Pooling Layer ---
		# This will pool over the entire time dimension, resulting in a
		# fixed-size output regardless of the initial trajectory length.
		self.pooling = nn.AdaptiveAvgPool1d(1)

		# --- 3. Final MLP Head ---
		# Projects the pooled features to the final embedding dimension.
		self.mlp_head = nn.Sequential(
			nn.Linear(current_channels, current_channels // 2),
			nn.SiLU(),
			nn.Linear(current_channels // 2, embedding_dim)
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""
		Forward pass of the embedder.

		Args:
			x (torch.Tensor): Input batch of trajectories.
							  Shape: (Batch, Features, Time) -> (B, m, n)

		Returns:
			torch.Tensor: The embedding vector for each trajectory.
						  Shape: (Batch, embedding_dim)
		"""
		# 1. Pass through convolutional backbone
		# x shape: (B, m, n)
		x = self.conv_backbone(x)
		# x shape after convs: (B, last_channel, n_reduced)

		# 2. Apply global average pooling
		x = self.pooling(x)
		# x shape after pooling: (B, last_channel, 1)

		# 3. Flatten for the MLP head
		x = x.squeeze(-1) # Remove the last dimension of size 1
		# x shape after squeeze: (B, last_channel)

		# 4. Pass through the final MLP head
		embedding = self.mlp_head(x)
		# embedding shape: (B, embedding_dim)
		
		return embedding


class MLP(nn.Module):
	def __init__(self, inp_dim, hidden_dim, out_dim):
		super(MLP, self).__init__()
		
		# MC Dropout Architecture
		self.mlp = nn.Sequential(
			nn.Linear(inp_dim, hidden_dim),
			# nn.BatchNorm1d(hidden_dim),
			nn.LayerNorm(hidden_dim),
			nn.ReLU(),

			nn.Linear(hidden_dim, hidden_dim),
			# nn.BatchNorm1d(hidden_dim),
			nn.LayerNorm(hidden_dim),
			nn.ReLU(),
			
			nn.Linear(hidden_dim, out_dim),
		)
	
	def forward(self, x):
		out = self.mlp(x)
		return out
	

class flow_guidance(nn.Module):
	
	def __init__(self, P, Pdot, Pddot, num_batch, t_fin, num_obs, cnn_emb, mlp_state, mlp_pred, point_net):
		
		
		super(flow_guidance, self).__init__()
		
		
		# P Matrices
		self.P = P.to(device)
		self.Pdot = Pdot.to(device)
		self.Pddot = Pddot.to(device)
		self.cnn_emb = cnn_emb
		self.mlp_state = mlp_state 
		self.mlp_pred = mlp_pred
		self.point_net = point_net


		
				
		# No. of Variables
		self.nvar = P.size(dim = 1)
		self.num = P.size(dim = 0)
		self.num_batch = num_batch
		self.num_obs = num_obs
		self.num_circles = 3
		self.num_obs_constraints = self.num_obs*self.num_circles*self.num

		self.num_partial = 10
		self.A_mat = torch.eye(self.nvar, device = device)
		self.A_eq_partial = self.A_mat[10:20, :]

		self.A_eq_x = torch.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.A_eq_partial ]  )
		self.A_eq_y = torch.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.A_eq_partial  ]  )


  
		self.A_projection = torch.eye(self.nvar, device = device)
		# self.A_projection = P

		# self.a_obs = 6.00
		# self.b_obs = 3.20
		self.a_ego = 2.35 
		self.b_ego = 1.2
		self.margin_longitudinal = 0.02
		self.margin_lateral = 0.02
		self.kappa_max = 0.3


		
		# Parameters
		  
		self.rho_obs = 1.
		self.rho_ineq = 1.0
		self.rho_projection = 0.0
		self.rho_lane = 1

		
		self.v_min = 0.001
		self.v_max = 18

		self.a_max = 6.0
		 
		self.A_obs = torch.tile(self.P, (self.num_obs*self.num_circles, 1))
		
		self.A_vel = self.Pdot
		self.A_acc = self.Pddot
		# self.A_projection = torch.eye(self.nvar, device = device)
		self.A_lane = torch.vstack((self.P, -self.P))
		
		self.A_v_des = self.Pdot   
		self.A_y_des = self.P

		self.maxiter = 20 # 20
  
		self.t_fin = t_fin
		
		self.tot_time = torch.linspace(0, t_fin, self.num, device=device)
		########################################
		
  		# RCL Loss
		self.rcl_loss = nn.MSELoss()
		self.soft = nn.Softplus()
		self.compute_obs_trajectories_batch = torch.vmap(self.compute_obs_trajectories, in_dims = (0, 0, 0, 0, 0, 0, 0 )  )
		self.compute_obs_ellipse_batch = torch.vmap(self.compute_obs_ellipse, in_dims = (0, 0 )  )
		self.eps = 0.0001
		

	
	def compute_boundary_layer_optim(self, init_state_ego, goal_pred, c_x_partial, c_y_partial):
	 
		x_init_vec = init_state_ego[:, 0].reshape(self.num_batch, 1) 
		y_init_vec = init_state_ego[:, 1].reshape(self.num_batch, 1) 
  
		vx_init_vec = init_state_ego[:, 2].reshape(self.num_batch, 1)
		vy_init_vec = init_state_ego[:, 3].reshape(self.num_batch, 1)
  
		ax_init_vec = init_state_ego[:, 4].reshape(self.num_batch, 1)
		ay_init_vec = init_state_ego[:, 5].reshape(self.num_batch, 1)
  
		x_fin_vec = goal_pred[:, 0].reshape(self.num_batch, 1)
		y_fin_vec = goal_pred[:, 1].reshape(self.num_batch, 1)
		
		
		b_eq_x = torch.hstack([x_init_vec, vx_init_vec, ax_init_vec, c_x_partial])
		b_eq_y = torch.hstack([y_init_vec, vy_init_vec, ay_init_vec, c_y_partial ])
	
	
		return b_eq_x, b_eq_y	
	
	def compute_mat_inv_optim(self):
		
		# cost_x = self.rho_obs * torch.mm(self.A_obs.T, self.A_obs) + \
		# 	  	 self.rho_ineq * torch.mm(self.A_acc.T, self.A_acc) + \
		# 		 self.rho_ineq * torch.mm(self.A_vel.T, self.A_vel) + \
		# 		 +2*torch.eye(self.nvar, device = device)

				 
		# cost_y = self.rho_obs * torch.mm(self.A_obs.T, self.A_obs) + \
		# 		 self.rho_ineq * torch.mm(self.A_acc.T, self.A_acc) + \
		# 		 self.rho_ineq * torch.mm(self.A_vel.T, self.A_vel) + \
		# 		 self.rho_lane * torch.mm(self.A_lane.T, self.A_lane)+2*torch.eye(self.nvar, device = device)
		
		
		cost_x = self.rho_ineq * torch.mm(self.A_acc.T, self.A_acc) + \
				 self.rho_ineq * torch.mm(self.A_vel.T, self.A_vel) + \
				 +20*torch.eye(self.nvar, device = device)+self.rho_projection*torch.mm(self.P.T, self.P)+\
				 self.rho_obs * torch.mm(self.A_obs.T, self.A_obs)

				 
		cost_y = self.rho_ineq * torch.mm(self.A_acc.T, self.A_acc) + \
				 self.rho_ineq * torch.mm(self.A_vel.T, self.A_vel) + \
				 self.rho_lane * torch.mm(self.A_lane.T, self.A_lane)+20*torch.eye(self.nvar, device = device)+self.rho_projection*torch.mm(self.P.T, self.P)+\
				 self.rho_obs * torch.mm(self.A_obs.T, self.A_obs)
		
		cost_mat_x = torch.vstack([torch.hstack([cost_x, self.A_eq_x.T]), torch.hstack([self.A_eq_x, torch.zeros((self.A_eq_x.shape[0], self.A_eq_x.shape[0]), device=device)])])
		cost_mat_y = torch.vstack([torch.hstack([cost_y, self.A_eq_y.T]), torch.hstack([self.A_eq_y, torch.zeros((self.A_eq_y.shape[0], self.A_eq_y.shape[0]), device=device)])])

		cost_mat_inv_x = torch.linalg.inv(cost_mat_x )
		cost_mat_inv_y = torch.linalg.inv(cost_mat_y )
  
		return cost_mat_inv_x, cost_mat_inv_y
	
	def compute_obs_trajectories(self, x_obs, y_obs, psi_obs, dim_x_obs, dim_y_obs, vx_obs, vy_obs):
	 
		x_obs_traj = (x_obs + vx_obs * self.tot_time[:, None]).T # num_obs x num
		y_obs_traj = (y_obs + vy_obs * self.tot_time[:, None]).T
		
		psi_obs_traj = torch.tile(psi_obs, (self.num,1)).T # num_obs x num
		
		x_obs_circles, y_obs_circles, psi_obs_circles = self.split(x_obs_traj, y_obs_traj, psi_obs_traj, dim_x_obs, dim_y_obs)
		x_obs_circles = x_obs_circles.reshape(self.num_obs*self.num*self.num_circles)
		y_obs_circles = y_obs_circles.reshape(self.num_obs*self.num*self.num_circles)
		psi_obs_circles = psi_obs_circles.reshape(self.num_obs*self.num*self.num_circles)
		
		return x_obs_circles.float(), y_obs_circles.float(), psi_obs_circles.float()
	

	def split(self, x_obs_traj, y_obs_traj, psi_obs_traj, dim_x_obs, dim_y_obs):
	 
		dist_centre = self.compute_centres(dim_x_obs, dim_y_obs) # num_obs x num_circles x num
				
		psi_obs_traj = torch.tile(psi_obs_traj,(self.num_circles,)).reshape(self.num_obs,self.num_circles,-1)
		x_obs_traj = torch.tile(x_obs_traj,(self.num_circles,)).reshape(self.num_obs,self.num_circles,-1)
		y_obs_traj = torch.tile(y_obs_traj,(self.num_circles,)).reshape(self.num_obs,self.num_circles,-1)

		x_temp = dist_centre*torch.cos(psi_obs_traj)
		y_temp = dist_centre*torch.sin(psi_obs_traj)

		x_obs_circles = x_obs_traj + x_temp
		y_obs_circles = y_obs_traj + y_temp

		x_obs_circles = x_obs_circles.reshape(self.num_circles*self.num_obs,-1)
		y_obs_circles = y_obs_circles.reshape(self.num_circles*self.num_obs,-1)
	   
		return x_obs_circles,y_obs_circles,psi_obs_traj.reshape(self.num_circles*self.num_obs,-1)

	def compute_centres(self,dim_x_obs, dim_y_obs):
	 
		r1 = torch.zeros(self.num_obs, device= device)
		r2 = (dim_x_obs-dim_y_obs)/2 
		r3 = -(dim_x_obs-dim_y_obs)/2 

		dist_centre = torch.vstack((r1, r2, r3)).T # num_obs x num_circles
		# dist_centre = torch.tile(dist_centre,(self.num,))
  
		# print(dist_centre.size())
  
		dist_centre = torch.tile(dist_centre,(self.num,)).reshape(self.num_obs,self.num,-1).permute(0,2,1) # num_obs x num_circles x num
  
		return dist_centre
	
	def compute_obs_ellipse(self,dim_x_obs, dim_y_obs):
		radius = dim_y_obs/2 
		a_obs_1 = self.a_ego + radius + self.margin_longitudinal
		b_obs_1 = self.b_ego + radius + self.margin_lateral

		a_obs = torch.tile(a_obs_1,(self.num_circles,1)).T.reshape(self.num_circles*self.num_obs)
		b_obs = torch.tile(b_obs_1,(self.num_circles,1)).T.reshape(self.num_circles*self.num_obs)

		a_obs_1 = a_obs
		b_obs_1 = b_obs

		a_obs = torch.tile(a_obs,(self.num,1)).T.reshape(self.num_circles*self.num_obs*self.num)
		b_obs = torch.tile(b_obs,(self.num,1)).T.reshape(self.num_circles*self.num_obs*self.num)

		return a_obs,b_obs
	
	def compute_alph_d(self, primal_sol, lamda_x, lamda_y, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs, d_v, d_a ):
	 
		primal_sol_x = primal_sol[:, 0:self.nvar]
		primal_sol_y = primal_sol[:, self.nvar:2 * self.nvar]	

		x = torch.mm(self.P, primal_sol_x.T).T
		xdot = torch.mm(self.Pdot, primal_sol_x.T).T 
		xddot = torch.mm(self.Pddot, primal_sol_x.T).T
  
		y = torch.mm(self.P, primal_sol_y.T).T
		ydot = torch.mm(self.Pdot, primal_sol_y.T).T
		yddot = torch.mm(self.Pddot, primal_sol_y.T).T

		########################################################## Obstacle update
  
		x_extend = torch.tile(x, (1, self.num_obs*self.num_circles))
		y_extend = torch.tile(y, (1, self.num_obs*self.num_circles))

		wc_alpha = (x_extend - x_obs_circle_traj)
		ws_alpha = (y_extend - y_obs_circle_traj)

		wc_alpha = wc_alpha.reshape(self.num_batch, self.num * self.num_obs*self.num_circles)
		ws_alpha = ws_alpha.reshape(self.num_batch, self.num * self.num_obs*self.num_circles)
  
		alpha_obs = torch.atan2(ws_alpha * a_obs, wc_alpha * b_obs)
		c1_d = 1.0 * self.rho_obs*(a_obs**2 * torch.cos(alpha_obs)**2 + b_obs**2 * torch.sin(alpha_obs)**2)
		c2_d = 1.0 * self.rho_obs*(a_obs * wc_alpha * torch.cos(alpha_obs) + b_obs * ws_alpha * torch.sin(alpha_obs))
  
		d_temp = c2_d/c1_d
		d_obs = torch.maximum(torch.ones((self.num_batch, self.num * self.num_obs*self.num_circles), device=device), d_temp)
  

		
		###############################################33
		wc_alpha_vx = xdot
		ws_alpha_vy = ydot

		alpha_v = torch.atan2( ws_alpha_vy, wc_alpha_vx)

		wc_alpha_ax = xddot
		ws_alpha_ay = yddot
		alpha_a = torch.atan2( ws_alpha_ay, wc_alpha_ax)

		c1_d_v = 1.0 * self.rho_ineq * (torch.cos(alpha_v)**2 + torch.sin(alpha_v)**2)
		c2_d_v = 1.0 * self.rho_ineq * (wc_alpha_vx * torch.cos(alpha_v) + ws_alpha_vy * torch.sin(alpha_v))
		
		d_temp_v = c2_d_v/c1_d_v

		# v_min_aug = torch.sqrt(d_a*torch.abs(torch.sin(alpha_a-alpha_v) )/self.kappa_max+0.0001)

		# d_v = torch.clip(d_temp_v,  v_min_aug, torch.tensor(self.v_max).to(device))
		d_v = torch.clip(d_temp_v,  torch.tensor(self.v_min).to(device), torch.tensor(self.v_max).to(device))
	
	
	
		#####################################################################
		
		

		c1_d_a = 1.0 * self.rho_ineq * (torch.cos(alpha_a)**2 + torch.sin(alpha_a)**2)
		c2_d_a = 1.0 * self.rho_ineq * (wc_alpha_ax * torch.cos(alpha_a) + ws_alpha_ay * torch.sin(alpha_a))

		d_temp_a = c2_d_a/c1_d_a
		# a_max_aug = (d_v**2)*(self.kappa_max)/(torch.abs(torch.sin(alpha_a-alpha_v) )+0.00001)

		# a_max_aug = (d_v**2)*(self.kappa_max)/(torch.abs(torch.sin(alpha_a-alpha_v) )+0.00001)
		
		# d_a = torch.clip(d_temp_a, torch.zeros((self.num_batch, self.num), device=device), a_max_aug )
		d_a = torch.clip(d_temp_a, torch.zeros((self.num_batch, self.num), device=device), torch.tensor(self.a_max).to(device) )
  


		# d_a = torch.clip(d_temp_a, torch.zeros((self.num_batch, self.num), device=device), torch.tensor(self.a_max).to(device) )
  
  
  
		############################### Lane 
  
		# Extending Dimension
		y_ub = y_ub[:, None]
		y_lb = y_lb[:, None]
  
		b_lane = torch.hstack(( y_ub * torch.ones((self.num_batch, self.num), device=device), -y_lb * torch.ones((self.num_batch, self.num), device=device)))

  
		s_lane = torch.maximum( torch.zeros((self.num_batch, 2 * self.num), device=device), -torch.mm(self.A_lane, primal_sol_y.T).T + b_lane)
		res_lane_vec = torch.mm(self.A_lane, primal_sol_y.T).T - b_lane + s_lane


		#########################################3

		res_ax_vec = xddot - d_a * torch.cos(alpha_a)
		res_ay_vec = yddot - d_a * torch.sin(alpha_a)
		
		res_vx_vec = xdot - d_v * torch.cos(alpha_v)
		res_vy_vec = ydot - d_v * torch.sin(alpha_v) 
  
		res_x_obs_vec = wc_alpha - a_obs * d_obs * torch.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - b_obs * d_obs * torch.sin(alpha_obs)
  
		res_vel_vec = torch.hstack([res_vx_vec,  res_vy_vec])
		res_acc_vec = torch.hstack([res_ax_vec,  res_ay_vec])
		res_obs_vec = torch.hstack([res_x_obs_vec, res_y_obs_vec   ])
		
  
  
		res_norm_batch = torch.linalg.norm(res_acc_vec, dim=1)**2 + \
						 torch.linalg.norm(res_vel_vec, dim=1)**2 +torch.linalg.norm(res_lane_vec, axis = 1)**2+torch.linalg.norm(res_obs_vec, axis = 1)**2
		
		# res_norm_batch = torch.sqrt( torch.sum(res_acc_vec**2, dim = 1) +self.eps )+torch.sqrt( torch.sum(res_vel_vec**2, dim = 1) +self.eps )\
		# 	             +torch.sqrt( torch.sum(res_lane_vec**2, dim = 1) +self.eps )+torch.sqrt( torch.sum(res_obs_vec**2, dim = 1) +self.eps )
	   

		lamda_x = lamda_x - \
	  			  self.rho_ineq * torch.mm(self.A_acc.T, res_ax_vec.T).T - \
			   	  self.rho_ineq * torch.mm(self.A_vel.T, res_vx_vec.T).T-\
			      self.rho_obs*torch.mm(self.A_obs.T, res_y_obs_vec.T).T
				  
		lamda_y = lamda_y - \
	  			  self.rho_ineq * torch.mm(self.A_acc.T, res_ay_vec.T).T - \
			   	  self.rho_ineq * torch.mm(self.A_vel.T, res_vy_vec.T).T - \
				  self.rho_lane * torch.mm(self.A_lane.T, res_lane_vec.T).T-\
				  self.rho_obs*torch.mm(self.A_obs.T, res_x_obs_vec.T).T
	  
	   
		return alpha_a, d_a, lamda_x, lamda_y, alpha_v, d_v, alpha_obs, d_obs, s_lane, res_norm_batch
	
	def compute_x(self, x_pred_traj, y_pred_traj, cost_mat_inv_x, cost_mat_inv_y, b_eq_x, b_eq_y, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, lamda_x, lamda_y, alpha_obs, d_obs, alpha_a, d_a, alpha_v, d_v, y_ub, y_lb, s_lane):
		
		b_ax_ineq = d_a * torch.cos(alpha_a)
		b_ay_ineq = d_a * torch.sin(alpha_a)

		b_vx_ineq = d_v * torch.cos(alpha_v)
		b_vy_ineq = d_v * torch.sin(alpha_v)
  
		temp_x_obs = d_obs * torch.cos(alpha_obs) * a_obs
		b_obs_x = x_obs_circle_traj + temp_x_obs
		 
		temp_y_obs = d_obs * torch.sin(alpha_obs) * b_obs
		b_obs_y = y_obs_circle_traj + temp_y_obs
		
		# Extending Dimension
		y_ub = y_ub[:, None]
		y_lb = y_lb[:, None]
  	
		b_lane = torch.hstack([y_ub * torch.ones((self.num_batch, self.num), device=device), -y_lb * torch.ones((self.num_batch, self.num), device=device)])
		b_lane_aug = b_lane - s_lane

		lincost_x = -lamda_x  - \
		   		 	self.rho_ineq * torch.mm(self.A_acc.T, b_ax_ineq.T).T - \
				 	self.rho_ineq * torch.mm(self.A_vel.T, b_vx_ineq.T).T -\
					self.rho_projection*torch.mm(self.P.T, x_pred_traj.T).T-\
					self.rho_obs*torch.mm(self.A_obs.T, b_obs_x.T).T
			
			
		lincost_y = -lamda_y - \
		   		 	self.rho_ineq * torch.mm(self.A_acc.T, b_ay_ineq.T).T - \
					self.rho_ineq * torch.mm(self.A_vel.T, b_vy_ineq.T).T - \
					self.rho_lane * torch.mm(self.A_lane.T, b_lane_aug.T).T-\
					self.rho_projection*torch.mm(self.P.T, y_pred_traj.T).T-\
					self.rho_obs*torch.mm(self.A_obs.T, b_obs_y.T).T
			

		
			
		   
		# print(cost_mat_inv_x.dtype, lincost_x.dtype, b_eq_x.dtype)
		# print(cost_mat_inv_x.size())
		sol_x = torch.mm(cost_mat_inv_x, torch.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = torch.mm(cost_mat_inv_y, torch.hstack(( -lincost_y, b_eq_y )).T).T

		primal_sol_x = sol_x[:,0:self.nvar]
		primal_sol_y = sol_y[:,0:self.nvar]

		primal_sol = torch.hstack([primal_sol_x, primal_sol_y])

		return primal_sol
	

	
	def custom_forward(self, goal_pred, c_x_partial, c_y_partial, init_state_ego, x_pred_traj, y_pred_traj, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, lamda_x, lamda_y, y_ub, y_lb, s_lane, alpha_v, alpha_a, alpha_obs, d_v, d_a, d_obs):	
		
		# # Boundary conditions
		b_eq_x, b_eq_y = self.compute_boundary_layer_optim(init_state_ego, goal_pred, c_x_partial, c_y_partial)
	 
		# Inverse Matrices
		cost_mat_inv_x, cost_mat_inv_y = self.compute_mat_inv_optim()

		accumulated_res_primal_list = []
		accumulated_res_fixed_point_list = []
		

		# primal_sol = torch.hstack(( c_x_pred, c_y_pred ))
		
		for i in range(0, self.maxiter):

			s_lane_prev = s_lane.clone()
			alpha_a_prev = alpha_a.clone()
			alpha_v_prev = alpha_v.clone()
			d_a_prev = d_a.clone()
			d_v_prev = d_v.clone()
			lamda_x_prev = lamda_x.clone()
			lamda_y_prev = lamda_y.clone()
			alpha_obs_prev = alpha_obs.clone()
			d_obs_prev = d_obs.clone()


			primal_sol = self.compute_x(x_pred_traj, y_pred_traj, cost_mat_inv_x, cost_mat_inv_y, b_eq_x, b_eq_y, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, lamda_x, lamda_y, alpha_obs, d_obs, alpha_a, d_a, alpha_v, d_v, y_ub, y_lb, s_lane)
		
			alpha_a, d_a, lamda_x, lamda_y, alpha_v, d_v, alpha_obs, d_obs, s_lane, res_norm_batch = self.compute_alph_d(primal_sol, lamda_x, lamda_y, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs, d_v, d_a )
	 
			accumulated_res_primal_list.append(res_norm_batch)

			fixed_point_residual = (torch.linalg.norm(lamda_x-lamda_x_prev, dim = 1)**2+torch.linalg.norm(lamda_y-lamda_y_prev, dim = 1)**2+
			                         torch.linalg.norm(alpha_v_prev-alpha_v, dim = 1)**2+torch.linalg.norm(d_v_prev-d_v, dim = 1)**2+\
									 torch.linalg.norm(alpha_obs_prev-alpha_obs, dim = 1)**2+torch.linalg.norm(d_obs_prev-d_obs, dim = 1)**2+\
									  torch.linalg.norm(alpha_a_prev-alpha_a, dim = 1)**2+torch.linalg.norm(d_a_prev-d_a, dim = 1)**2+torch.linalg.norm(s_lane_prev-s_lane, dim = 1)**2)

			
			# fixed_point_residual = (torch.sqrt(torch.sum( (lamda_x-lamda_x_prev)**2, dim = 1)+self.eps)+torch.sqrt( torch.sum((lamda_y-lamda_y_prev)**2, dim = 1))+
			#                          torch.sqrt( torch.sum( (alpha_v_prev-alpha_v)**2, dim = 1)+self.eps)+torch.sqrt(  torch.sum( (d_v_prev-d_v)**2, dim = 1)+self.eps)+\
			# 						 torch.sqrt( torch.sum( (alpha_obs_prev-alpha_obs)**2, dim = 1)+self.eps)+torch.sqrt( torch.sum( (d_obs_prev-d_obs)**2, dim = 1)+self.eps)+\
			# 						  torch.sqrt( torch.sum( (alpha_a_prev-alpha_a)**2, dim = 1)+self.eps)+torch.sqrt(  torch.sum( (d_a_prev-d_a)**2, dim = 1)+self.eps)+torch.sqrt( torch.sum( (s_lane_prev-s_lane)**2, dim = 1)+self.eps))

			
			
			
			accumulated_res_fixed_point_list.append(fixed_point_residual)


		
		res_primal_stack = torch.stack(accumulated_res_primal_list )
		res_fixed_point_stack = torch.stack(accumulated_res_fixed_point_list )
  
		accumulated_res_primal = torch.sum(res_primal_stack, dim = 0)/(self.maxiter)
		accumulated_res_fixed_point = torch.sum(res_fixed_point_stack, dim = 0)/self.maxiter

	
		return 	primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	

	def decoder_function(self, inp_norm, obs_data_scaled, init_state_ego, y_ub, y_lb, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, x_pred_traj, y_pred_traj):


		# x_pred_traj = torch.mm(self.P, c_x_pred.T).T 
		# y_pred_traj = torch.mm(self.P, c_y_pred.T).T 
		

		traj_input = torch.hstack(( x_pred_traj, y_pred_traj  ))
		# print(traj_input.size())

		traj_input = traj_input.reshape(self.num_batch, 2, self.num)
		traj_emb = self.cnn_emb(traj_input)
		state_emb = self.mlp_state(inp_norm)
		obs_emb = self.point_net(obs_data_scaled)

		emb_aug = torch.hstack(( state_emb, traj_emb, obs_emb   ))

		neural_output_batch = self.mlp_pred(emb_aug)

		
		lamda = neural_output_batch[:, 0: 2*self.nvar]
		s_lane = neural_output_batch[:, 2*self.nvar: 2*self.nvar+2*self.num]
		alpha = neural_output_batch[:, 2*self.nvar+2*self.num:  2*self.nvar+2*self.num+(2*self.num)+self.num_obs_constraints]
		d =  neural_output_batch[:,  2*self.nvar+2*self.num+(2*self.num)+self.num_obs_constraints : 2*self.nvar+2*self.num+2*(2*self.num)+2*self.num_obs_constraints]
		goal_pred = neural_output_batch[:,  2*self.nvar+2*self.num+2*(2*self.num)+2*self.num_obs_constraints: 2*self.nvar+2*self.num+2*(2*self.num)+2*self.num_obs_constraints+2  ]
		c_partial = neural_output_batch[:,  2*self.nvar+2*self.num+2*(2*self.num)+2*self.num_obs_constraints+2 :2*self.nvar+2*self.num+2*(2*self.num)+2*self.num_obs_constraints+2+2*self.num_partial   ]

		c_x_partial = c_partial[:, 0: self.num_partial]
		c_y_partial = c_partial[:, self.num_partial: 2*self.num_partial]
				

		alpha_a = alpha[:, 0 : self.num ]
		alpha_v = alpha[:, self.num : 2*self.num ]
		alpha_obs = alpha[:, 2*self.num: 2*self.num+self.num_obs_constraints]

		alpha_v = torch.clip( alpha_v, -torch.pi*torch.ones(( self.num_batch, self.num  ), device = device), torch.pi*torch.ones(( self.num_batch, self.num  ), device = device)  )
		alpha_a = torch.clip( alpha_a, -torch.pi*torch.ones(( self.num_batch, self.num  ), device = device), torch.pi*torch.ones(( self.num_batch, self.num  ), device = device)  )
		alpha_a = torch.clip( alpha_a, -torch.pi*torch.ones(( self.num_batch, self.num  ), device = device), torch.pi*torch.ones(( self.num_batch, self.num  ), device = device)  )

		
		d_a = d[:, 0 : self.num]
		d_v = d[:, self.num : 2*self.num ]
		d_obs = d[:, 2*self.num: 2*self.num+self.num_obs_constraints]

		d_obs = torch.maximum(torch.ones((self.num_batch, self.num * self.num_obs*self.num_circles), device=device), d_obs)
		d_a = torch.clip(d_a, torch.zeros((self.num_batch, self.num), device=device), torch.tensor(self.a_max).to(device) )
		d_v = torch.clip(d_v,  torch.tensor(self.v_min).to(device), torch.tensor(self.v_max).to(device))
	
		s_lane = torch.maximum( torch.zeros((self.num_batch, 2 * self.num), device=device), s_lane)
		lamda_x = lamda[:, 0:self.nvar]
		lamda_y = lamda[:, self.nvar:2*self.nvar]

		primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack =  self.custom_forward(goal_pred, c_x_partial, c_y_partial, init_state_ego, x_pred_traj, y_pred_traj, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, lamda_x, lamda_y, y_ub, y_lb, s_lane, alpha_v, alpha_a, alpha_obs, d_v, d_a, d_obs)	
		
		return primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	


	def ss_loss(self, accumulated_res_primal, accumulated_res_fixed_point, primal_sol, x_pred_traj, y_pred_traj):

		primal_loss = (0.5 * (torch.mean(accumulated_res_primal)))
		fixed_point_loss = (0.5 * (torch.mean(accumulated_res_fixed_point)))
  
		primal_sol_x = primal_sol[:, 0:self.nvar]
		primal_sol_y = primal_sol[:, self.nvar:2 * self.nvar]	
		
		x = torch.mm(self.P, primal_sol_x.T).T 
		y = torch.mm(self.P, primal_sol_y.T).T 
		
	
		traj_loss = 0.05*self.rcl_loss(x, x_pred_traj)+0.5*self.rcl_loss(y, y_pred_traj)

		# smoothness = 0.5*torch.mean(torch.linalg.norm(primal_sol, dim = 1))
		obj_value = traj_loss
	
		loss = primal_loss+0.03*fixed_point_loss+obj_value
 
		return loss, fixed_point_loss, primal_loss, obj_value
	


	def forward(self, inp_state, init_state_ego, y_ub, y_lb, median_state, iqr_state, obs_data_min, obs_data_max, x_init_obs, y_init_obs, vx_init_obs, vy_init_obs, psi_init_obs, dim_x_obs, dim_y_obs, obs_data, x_pred_traj, y_pred_traj):

		inp_norm = (inp_state-median_state)/(iqr_state)
		# inp_norm = inp_state

		obs_data_scaled = (obs_data - obs_data_min) / (obs_data_max - obs_data_min)

		x_obs_circle_traj, y_obs_circle_traj, psi_obs_circle_traj = self.compute_obs_trajectories_batch(x_init_obs, y_init_obs, psi_init_obs, dim_x_obs, dim_y_obs, vx_init_obs, vy_init_obs)
		a_obs, b_obs = self.compute_obs_ellipse_batch(dim_x_obs, dim_y_obs)
  

		# Decode y
		primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack = self.decoder_function(inp_norm, obs_data_scaled, init_state_ego, y_ub, y_lb, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, x_pred_traj, y_pred_traj)

		# predict_traj = (P_diag @ primal_sol.T).T
		# predict_acc = (Pddot_diag @ primal_sol.T).T

		return primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	

	

	

	




	

	

	

	
		
	
