import json
import random
import ipaddress

# --- CONFIGURATION ---
OUTPUT_FILENAME = "cisco_iosxr_telemetry_large_dataset.jsonl"
NUM_EXAMPLES = 10000  # Set this to 10000 or 50000 for a massive dataset

# --- DATA POOLS ---

# Source: YangModels/vendor/cisco/xr
FEATURE_MAP = {
    # --- NEW / RESTORED FROM PREVIOUS DATASET ---
    "BGP": {
        "description": "Border Gateway Protocol (BGP) neighbor and session stats",
        "sensor_paths": [
            "Cisco-IOS-XR-ipv4-bgp-oper:bgp/instances/instance/instance-active/default-vrf/sessions",
            "Cisco-IOS-XR-ipv4-bgp-oper:bgp/instances/instance/instance-active/default-vrf/neighbors/neighbor",
            "Cisco-IOS-XR-ipv4-bgp-oper:bgp/instances/instance/instance-active/default-vrf/process-info",
            "Cisco-IOS-XR-ipv4-bgp-oper:bgp/instances/instance/instance-active/vrfs/vrf/globals"
        ],
        "group_prefix": "BGP"
    },
    "OSPF": {
        "description": "OSPFv2 process information and neighbor states",
        "sensor_paths": [
            "Cisco-IOS-XR-ipv4-ospf-oper:ospf/processes/process/default-vrf/process-information",
            "Cisco-IOS-XR-ipv4-ospf-oper:ospf/processes/process/default-vrf/neighbor-details/neighbor-detail",
            "Cisco-IOS-XR-ipv4-ospf-oper:ospf/processes/process/default-vrf/statistics",
            "Cisco-IOS-XR-ipv4-ospf-oper:ospf/processes/process/default-vrf/areas/area"
        ],
        "group_prefix": "OSPF"
    },
    "Interface_Stats": {
        "description": "Interface counters (packets, errors, data rate)",
        "sensor_paths": [
            "Cisco-IOS-XR-infra-statsd-oper:infra-statistics/interfaces/interface/latest/generic-counters",
            "Cisco-IOS-XR-infra-statsd-oper:infra-statistics/interfaces/interface/data-rate",
            "Cisco-IOS-XR-pfi-im-cmd-oper:interfaces/interface-xr/interface",
            "Cisco-IOS-XR-drivers-media-eth-oper:ethernet-interface/interfaces/interface/phy-info"
        ],
        "group_prefix": "IFACE"
    },
    "IPv6_Neighbor": {
        "description": "IPv6 Neighbor Discovery (ND) cache and host addresses",
        "sensor_paths": [
            "Cisco-IOS-XR-ipv6-nd-oper:ipv6-node-discovery/nodes/node/neighbor-interfaces/neighbor-interface/host-addresses/host-address",
            "Cisco-IOS-XR-ipv6-nd-oper:ipv6-node-discovery/nodes/node/interfaces/interface"
        ],
        "group_prefix": "IPv6-ND"
    },
    "LLDP": {
        "description": "Link Layer Discovery Protocol (LLDP) neighbors",
        "sensor_paths": [
            "Cisco-IOS-XR-ethernet-lldp-oper:lldp/nodes/node/neighbors/detail",
            "Cisco-IOS-XR-ethernet-lldp-oper:lldp/nodes/node/statistics"
        ],
        "group_prefix": "LLDP"
    },
    "ACL_Counters": {
        "description": "Access Control List (ACL) hit counters",
        "sensor_paths": [
            "Cisco-IOS-XR-ip-pfilter-oper:ipv4-acl-and-prefix-list/access-list-manager/access-lists/access-list/sequence-numbers/sequence-number",
            "Cisco-IOS-XR-ip-pfilter-oper:ipv6-acl-and-prefix-list/access-list-manager/access-lists/access-list/sequence-numbers/sequence-number"
        ],
        "group_prefix": "ACL"
    },

    # --- ADVANCED / NEW FEATURES ---
    "SRv6": {
        "description": "Segment Routing v6 (SRv6) locators and behaviors",
        "sensor_paths": [
            "Cisco-IOS-XR-segment-routing-srv6-oper:srv6/active/locators/locator",
            "Cisco-IOS-XR-segment-routing-srv6-oper:srv6/standby/manager",
            "Cisco-IOS-XR-segment-routing-srv6-oper:srv6/active/sids/sid"
        ],
        "group_prefix": "SRv6"
    },
    "MPLS_TE": {
        "description": "MPLS Traffic Engineering tunnel statistics",
        "sensor_paths": [
            "Cisco-IOS-XR-mpls-te-oper:mpls-te/tunnels/summary",
            "Cisco-IOS-XR-mpls-te-oper:mpls-te/p2mp/tunnels/tunnel-heads/tunnel-head",
            "Cisco-IOS-XR-mpls-te-oper:mpls-te/signalling/counters"
        ],
        "group_prefix": "MPLS-TE"
    },
    "QoS": {
        "description": "Quality of Service (QoS) policy-map statistics",
        "sensor_paths": [
            "Cisco-IOS-XR-qos-ma-oper:qos/interface-table/interface/output/service-policy-names/service-policy-instance/statistics",
            "Cisco-IOS-XR-qos-ma-oper:qos/interface-table/interface/input/service-policy-names/service-policy-instance/statistics"
        ],
        "group_prefix": "QoS"
    },
    "System_Health": {
        "description": "CPU, Memory, and Filesystem monitoring",
        "sensor_paths": [
            "Cisco-IOS-XR-wdsysmon-fd-oper:system-monitoring/cpu-utilization",
            "Cisco-IOS-XR-nto-misc-oper:memory-summary/nodes/node/summary",
            "Cisco-IOS-XR-shellutil-filesystem-oper:file-system/node/file-system-resources"
        ],
        "group_prefix": "SYS-HEALTH"
    },
    "L2VPN_EVPN": {
        "description": "L2VPN and EVPN operational data",
        "sensor_paths": [
            "Cisco-IOS-XR-l2vpn-oper:l2vpn/active/xconnects",
            "Cisco-IOS-XR-l2vpn-oper:l2vpn/active/l2vpn-collaborators",
            "Cisco-IOS-XR-evpn-oper:evpn/nodes/node/summary"
        ],
        "group_prefix": "L2VPN"
    },
    "ISIS": {
        "description": "ISIS adjacency and topology data",
        "sensor_paths": [
            "Cisco-IOS-XR-clns-isis-oper:isis/instances/instance/levels/level/adjacencies",
            "Cisco-IOS-XR-clns-isis-oper:isis/instances/instance/statistics-global"
        ],
        "group_prefix": "ISIS"
    },
    "Optical": {
        "description": "Optical controller and coherent DSP stats",
        "sensor_paths": [
            "Cisco-IOS-XR-controller-optics-oper:optics-oper/optics-ports/optics-port/optics-info",
            "Cisco-IOS-XR-controller-coherent-d-s-p-oper:coherent-dsp-oper/coherent-dsp-ports/coherent-dsp-port/coherent-dsp-info"
        ],
        "group_prefix": "OPTICS"
    }
}

# 2. Telemetry Parameters
ENCODINGS = ["gpb", "self-describing-gpb", "json"]
PROTOCOLS = ["grpc", "tcp"]
TLS_MODES = ["tls", "no-tls"]
SAMPLE_INTERVALS = [10000, 30000, 60000, 300000] # ms

# 3. Phrasing Templates (For variety)
VERBS_GENERATE = ["Generate", "Create", "Build", "Construct", "Write", "Output"]
VERBS_MONITOR = ["monitor", "track", "stream", "collect", "observe", "watch"]
NOUNS_CONFIG = ["configuration", "config", "telemetry setup", "CLI commands", "model-driven telemetry"]

TEMPLATES = [
    # Template 0: Formal
    "{verb_gen} IOS XR telemetry {noun_config} for {feature}. Server: {ip}, Port: {port}, Protocol: {proto} {tls}, Encoding: {enc}. Interval: {interval}ms.",
    
    # Template 1: Casual / Engineering request
    "I need to {verb_mon} {feature} on my Cisco routers. Stream the data to {ip}:{port} every {interval}ms using {enc} and {proto}.",
    
    # Template 2: Minimalist / Imperative
    "Configure model-driven telemetry. Sensor: {feature}. Destination: {ip} port {port}. Encoding: {enc}. Protocol: {proto} {tls}.",
    
    # Template 3: Question style
    "How do I {verb_mon} {feature} data using {proto} (no-tls)? Send it to {ip} on port {port} with {enc} encoding.",
    
    # Template 4: Verbose / Detailed
    "Please provide the full Cisco IOS XR CLI to enable streaming telemetry for {feature} ({desc}). The collector IP is {ip} and is listening on port {port}. Use {proto} transport with {tls} enabled. The sample interval should be set to {interval} milliseconds.",
    
    # Template 5: Short / Lazy
    "{verb_gen} telemetry for {feature} -> {ip}:{port}, {proto}, {enc}.",
]

# --- HELPER FUNCTIONS ---

def generate_random_ip():
    """Generates a random IPv4 address."""
    if random.choice([True, False]):
        # Public-looking IP
        return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}"
    else:
        # Private IP for realism
        return f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"

def generate_random_port():
    return random.randint(5000, 65000)

def generate_example():
    """Constructs a single training example."""
    
    # 1. Pick a feature/protocol
    feature_key = random.choice(list(FEATURE_MAP.keys()))
    feature_data = FEATURE_MAP[feature_key]
    
    # 2. Pick specific params
    ip = generate_random_ip()
    port = generate_random_port()
    encoding = random.choice(ENCODINGS)
    transport = random.choice(PROTOCOLS)
    tls = random.choice(TLS_MODES) if transport == "grpc" else ""
    interval = random.choice(SAMPLE_INTERVALS)
    
    sensor_paths = feature_data["sensor_paths"]
    # Randomly pick 1 to 3 paths for this config to create variety and robustness
    # Sometimes users want just one specific path, sometimes the whole group
    num_paths = random.randint(1, min(3, len(sensor_paths)))
    selected_paths = random.sample(sensor_paths, k=num_paths)
    
    # 3. Construct the Completion (The IOS XR Config)
    group_id = f"{feature_data['group_prefix']}-STATS"
    sub_id = f"SUB-{feature_data['group_prefix']}"
    dest_group = f"DG-{feature_data['group_prefix']}"
    
    config_lines = ["telemetry model-driven"]
    
    # Sensor Group
    config_lines.append(f" sensor-group {group_id}")
    for path in selected_paths:
        config_lines.append(f"  sensor-path {path}")
    config_lines.append(" !")
    
    # Subscription
    config_lines.append(f" subscription {sub_id}")
    config_lines.append(f"  sensor-group-id {group_id} sample-interval {interval}")
    config_lines.append(f"  destination-group {dest_group}")
    config_lines.append(" !")
    
    # Destination Group
    config_lines.append(f" destination-group {dest_group}")
    
    protocol_str = f"protocol {transport}"
    if transport == "grpc":
        protocol_str += f" {tls}"
        
    config_lines.append(f"  address-family ipv4 {ip} port {port}")
    config_lines.append(f"   encoding {encoding}")
    config_lines.append(f"   {protocol_str}")
    config_lines.append("  !")
    config_lines.append(" !")
    config_lines.append("!")
    
    completion_text = "\n".join(config_lines)
    
    # 4. Construct the Prompt (Natural Language Request)
    template = random.choice(TEMPLATES)
    
    # Fill in the template
    prompt = template.format(
        verb_gen=random.choice(VERBS_GENERATE),
        verb_mon=random.choice(VERBS_MONITOR),
        noun_config=random.choice(NOUNS_CONFIG),
        feature=feature_key,
        desc=feature_data['description'],
        ip=ip,
        port=port,
        proto=transport,
        tls=tls if transport == "grpc" else "(no TLS option)",
        enc=encoding,
        interval=interval
    )
    
    # Clean up artifacts (e.g., double spaces if TLS was empty)
    prompt = prompt.replace("  ", " ").replace(" ,", ",").strip()

    return {
        "prompt": prompt,
        "completion": completion_text
    }

# --- MAIN EXECUTION ---

def main():
    print(f"Generating {NUM_EXAMPLES} examples...")
    
    with open(OUTPUT_FILENAME, "w") as f:
        for i in range(NUM_EXAMPLES):
            example = generate_example()
            f.write(json.dumps(example) + "\n")
            
    print(f"Success! File saved as: {OUTPUT_FILENAME}")
    
    # Show a few examples to verify variety
    print("\n--- Sample 1 (Formal) ---")
    print(json.dumps(generate_example(), indent=2))
    print("\n--- Sample 2 (Casual) ---")
    print(json.dumps(generate_example(), indent=2))

if __name__ == "__main__":
    main()