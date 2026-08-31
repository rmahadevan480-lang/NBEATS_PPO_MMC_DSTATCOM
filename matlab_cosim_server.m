function matlab_cosim_server(host, port)
% Reference MATLAB-side server for the N-BEATS/PPO MMC-DSTATCOM interface.
% The included plant_step is a reduced-order protocol test model, not the
% unavailable original Simulink switching plant.
if nargin < 1, host = "127.0.0.1"; end
if nargin < 2, port = 50007; end
fprintf("Starting MATLAB co-simulation server on %s:%d\n", host, port);
server = tcpserver(host, port, "Timeout", 5); configureTerminator(server, "LF");
state = struct('vrms_pu',1.0,'thd_pct',2.5,'q_error_pu',0.05,'vdc_pu',1.0,'pv_power_pu',0.8);
while true
    if server.NumBytesAvailable == 0, pause(0.001); continue; end
    line = readline(server); if strlength(strtrim(line)) == 0, continue; end
    try
        packet = jsondecode(char(line));
        if isfield(packet,'action'), action = double(packet.action(:)'); else, action = [0 0 0]; end
        if numel(action) ~= 3, action = [0 0 0]; end
        if isfield(packet,'time'), t = double(packet.time); else, t = 0; end
        state = plant_step(state, action, t, 0.01);
        if isfield(packet,'seq'), reply.seq = packet.seq; else, reply.seq = -1; end
        reply.state = state; writeline(server, jsonencode(reply));
    catch ME
        writeline(server, jsonencode(struct('error',ME.message)));
    end
end
end
function state = plant_step(state, action, t, dt)
support = mean(max(min(action,1),-1)); sag = 0; harmonic = 0;
if t >= 1.0 && t < 1.6, sag = 0.20; end
if t >= 2.5 && t < 3.3, harmonic = 7.0; end
load_pu = 0.72 + 0.08*sin(2*pi*t/1.4); if t >= 4.0, load_pu = load_pu + 0.20; end
pv_pu = 0.78 + 0.12*sin(2*pi*t/5); if t >= 3.1, pv_pu = 0.70*pv_pu; end
pv_pu = max(min(pv_pu,1.05),0.05); target_v = 1-sag+0.025*(pv_pu-load_pu); target_q = 0.22*(load_pu-0.70); base_thd = 2.1+3*max(load_pu-0.70,0)+harmonic;
state.vrms_pu = state.vrms_pu + dt/0.06*((target_v+0.12*support)-state.vrms_pu);
state.q_error_pu = state.q_error_pu + dt/0.05*((target_q-0.60*support)-state.q_error_pu);
state.thd_pct = state.thd_pct + dt/0.07*(max(0.4,base_thd-5*abs(support))-state.thd_pct);
state.vdc_pu = state.vdc_pu + dt/0.12*((1+0.018*(pv_pu-load_pu)-0.015*abs(support))-state.vdc_pu);
state.pv_power_pu = pv_pu;
end
