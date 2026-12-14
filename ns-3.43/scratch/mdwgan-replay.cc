/*
 * mdwgan-replay.cc - Packet-level replay of recorded MD-WGAN training rounds.
 *
 * The Python harness computes per-round latency from an analytical channel
 * (log-distance path loss + Shannon rate).  This program replays the *actual*
 * exchanges a training run made -- which vehicles were active in each round,
 * how many synchronisation steps it took, and in which direction each message
 * went -- over the ns-3 IEEE 802.11p stack, so latency includes medium access,
 * contention, retransmission and packet loss.
 *
 * Topology mirrors the analytical model: RSU g sits at x = g * 2R on a straight
 * road; the vehicles of its pool move along the road within distance [5, R] of
 * it at 15-60 m/s and reflect at the cell edge (handover to a comparable
 * position).  All RSUs share one 802.11p channel, so neighbouring cells
 * interfere near their common edge.
 *
 * Each message is one TCP connection carrying `payload` bytes (the generator
 * parameters plus protocol overhead).  A synchronisation step closes when every
 * expected downlink has been received by its vehicle and every expected uplink
 * by the RSU, or when `stepTimeout` expires; the step is then counted with the
 * messages that did complete.  A vehicle that is in both the down and up set
 * replies only after its downlink has fully arrived.
 *
 * Trace (input) CSV, one row per (rsu, round):
 *   rsu,round,steps,down,up        down/up = space-separated local vehicle ids
 * Output CSV, one row per (rsu, round):
 *   rsu,round,steps,latency_s,down_exp,down_ok,up_exp,up_ok,timed_out_steps
 */
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/wifi-module.h"
#include "ns3/yans-wifi-helper.h"

#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("MdWganReplay");

namespace
{

struct TraceRow
{
    uint32_t rsu, round, steps;
    std::vector<uint32_t> down, up;
};

struct Hdr
{
    uint32_t rsu, step, kind; // kind 0 = downlink, 1 = uplink
};

const uint32_t kPort = 5000;
const uint32_t kHdr = 12;

class Replay;
Replay* g_replay = nullptr;

class Replay
{
  public:
    uint32_t nRsu, pool, payload;
    double stepTimeout;
    NodeContainer rsus, vehicles;
    std::vector<Ipv4Address> rsuAddr, vehAddr;
    std::map<uint32_t, std::vector<TraceRow>> rows; // per RSU, in order
    std::ofstream out;

    // Per-RSU progress
    struct RsuState
    {
        size_t row = 0;
        uint32_t stepInRow = 0;
        uint32_t stepId = 0; // global, unique per RSU
        double rowStart = 0, stepStart = 0;
        std::set<uint32_t> downPending, upPending;
        uint32_t downOk = 0, upOk = 0, downExp = 0, upExp = 0, timeouts = 0;
        EventId timer;
        bool done = false;
    };

    std::vector<RsuState> st;

    // Receive-side assembly per accepted socket
    struct RxState
    {
        uint32_t bytes = 0;
        uint8_t hdr[kHdr];
        bool hdrDone = false;
        Hdr h;
        uint32_t fromVeh = 0; // for uplinks
    };

    std::map<Ptr<Socket>, RxState> rx;

    // Send-side state
    struct TxState
    {
        uint32_t sent = 0;
        uint8_t hdr[kHdr];
    };

    std::map<Ptr<Socket>, TxState> tx;
    std::vector<Ptr<Socket>> keep;

    uint32_t VehNode(uint32_t rsu, uint32_t local) const
    {
        return rsu * pool + local;
    }

    void StartRsu(uint32_t g)
    {
        RsuState& s = st[g];
        if (s.row >= rows[g].size())
        {
            s.done = true;
            return;
        }
        const TraceRow& r = rows[g][s.row];
        s.rowStart = Simulator::Now().GetSeconds();
        s.stepInRow = 0;
        s.downOk = s.upOk = s.downExp = s.upExp = s.timeouts = 0;
        (void)r;
        StartStep(g);
    }

    void StartStep(uint32_t g)
    {
        RsuState& s = st[g];
        const TraceRow& r = rows[g][s.row];
        s.stepId++;
        s.stepStart = Simulator::Now().GetSeconds();
        s.downPending.clear();
        s.upPending.clear();
        std::set<uint32_t> downSet(r.down.begin(), r.down.end());
        for (uint32_t v : r.down)
        {
            s.downPending.insert(v);
            s.downExp++;
            SendMsg(rsus.Get(g), vehAddr[VehNode(g, v)], Hdr{g, s.stepId, 0});
        }
        for (uint32_t v : r.up)
        {
            s.upPending.insert(v);
            s.upExp++;
            if (!downSet.count(v))
            {
                // Uplink not conditioned on a downlink this step: send now.
                SendMsg(vehicles.Get(VehNode(g, v)), rsuAddr[g], Hdr{g, s.stepId, 1});
            }
        }
        s.timer = Simulator::Schedule(Seconds(stepTimeout), &Replay::OnTimeout, this, g,
                                      s.stepId);
        CheckStep(g);
    }

    void OnTimeout(uint32_t g, uint32_t stepId)
    {
        RsuState& s = st[g];
        if (s.stepId != stepId || s.done)
        {
            return;
        }
        s.timeouts++;
        s.downPending.clear();
        s.upPending.clear();
        EndStep(g);
    }

    void CheckStep(uint32_t g)
    {
        RsuState& s = st[g];
        if (s.downPending.empty() && s.upPending.empty())
        {
            Simulator::Cancel(s.timer);
            EndStep(g);
        }
    }

    void EndStep(uint32_t g)
    {
        RsuState& s = st[g];
        const TraceRow& r = rows[g][s.row];
        s.stepInRow++;
        if (s.stepInRow < r.steps)
        {
            // Schedule rather than recurse, so socket callbacks unwind first.
            Simulator::ScheduleNow(&Replay::StartStep, this, g);
            return;
        }
        double lat = Simulator::Now().GetSeconds() - s.rowStart;
        out << g << "," << r.round << "," << r.steps << "," << lat << "," << s.downExp << ","
            << s.downOk << "," << s.upExp << "," << s.upOk << "," << s.timeouts << "\n";
        s.row++;
        Simulator::ScheduleNow(&Replay::StartRsu, this, g);
    }

    // ---- messaging ------------------------------------------------------
    void SendMsg(Ptr<Node> from, Ipv4Address to, Hdr h)
    {
        Ptr<Socket> s = Socket::CreateSocket(from, TcpSocketFactory::GetTypeId());
        TxState t;
        std::memcpy(t.hdr, &h, kHdr);
        tx[s] = t;
        keep.push_back(s);
        s->SetConnectCallback(MakeCallback(&Replay::OnConnected, this),
                              MakeCallback(&Replay::OnConnectFail, this));
        s->SetSendCallback(MakeCallback(&Replay::OnSendSpace, this));
        s->Connect(InetSocketAddress(to, kPort));
    }

    void OnConnected(Ptr<Socket> s)
    {
        Pump(s);
    }

    void OnConnectFail(Ptr<Socket> s)
    {
        tx.erase(s);
    }

    void OnSendSpace(Ptr<Socket> s, uint32_t)
    {
        Pump(s);
    }

    void Pump(Ptr<Socket> s)
    {
        auto it = tx.find(s);
        if (it == tx.end())
        {
            return;
        }
        TxState& t = it->second;
        while (t.sent < payload)
        {
            uint32_t avail = s->GetTxAvailable();
            if (avail == 0)
            {
                return;
            }
            uint32_t n = std::min<uint32_t>(avail, payload - t.sent);
            Ptr<Packet> p;
            if (t.sent < kHdr)
            {
                uint32_t h = std::min<uint32_t>(n, kHdr - t.sent);
                std::vector<uint8_t> buf(n, 0);
                std::memcpy(buf.data(), t.hdr + t.sent, h);
                p = Create<Packet>(buf.data(), n);
            }
            else
            {
                p = Create<Packet>(n);
            }
            int r = s->Send(p);
            if (r <= 0)
            {
                return;
            }
            t.sent += r;
        }
        s->Close();
        tx.erase(it);
    }

    void Listen(Ptr<Node> n)
    {
        Ptr<Socket> l = Socket::CreateSocket(n, TcpSocketFactory::GetTypeId());
        l->Bind(InetSocketAddress(Ipv4Address::GetAny(), kPort));
        l->Listen();
        l->SetAcceptCallback(MakeNullCallback<bool, Ptr<Socket>, const Address&>(),
                             MakeCallback(&Replay::OnAccept, this));
        keep.push_back(l);
    }

    void OnAccept(Ptr<Socket> s, const Address& from)
    {
        RxState r;
        Ipv4Address a = InetSocketAddress::ConvertFrom(from).GetIpv4();
        for (uint32_t i = 0; i < vehAddr.size(); ++i)
        {
            if (vehAddr[i] == a)
            {
                r.fromVeh = i;
            }
        }
        rx[s] = r;
        s->SetRecvCallback(MakeCallback(&Replay::OnRecv, this));
        keep.push_back(s);
    }

    void OnRecv(Ptr<Socket> s)
    {
        Ptr<Packet> p;
        while ((p = s->Recv()))
        {
            RxState& r = rx[s];
            uint32_t sz = p->GetSize();
            if (!r.hdrDone)
            {
                std::vector<uint8_t> buf(sz);
                p->CopyData(buf.data(), sz);
                uint32_t need = kHdr - r.bytes;
                uint32_t c = std::min(need, sz);
                std::memcpy(r.hdr + r.bytes, buf.data(), c);
                if (r.bytes + c >= kHdr)
                {
                    r.hdrDone = true;
                    std::memcpy(&r.h, r.hdr, kHdr);
                }
            }
            r.bytes += sz;
            if (r.hdrDone && r.bytes >= payload)
            {
                Complete(s, r);
                rx.erase(s);
                return;
            }
        }
    }

    void Complete(Ptr<Socket> s, const RxState& r)
    {
        uint32_t g = r.h.rsu;
        RsuState& st_ = st[g];
        if (r.h.step != st_.stepId || st_.done)
        {
            return; // stale message from a timed-out step
        }
        if (r.h.kind == 0)
        {
            // Downlink arrived at a vehicle: find its local id.
            uint32_t node = s->GetNode()->GetId() - nRsu;
            uint32_t local = node - g * pool;
            if (st_.downPending.erase(local))
            {
                st_.downOk++;
                if (st_.upPending.count(local))
                {
                    SendMsg(vehicles.Get(node), rsuAddr[g], Hdr{g, st_.stepId, 1});
                }
            }
        }
        else
        {
            uint32_t local = r.fromVeh - g * pool;
            if (st_.upPending.erase(local))
            {
                st_.upOk++;
            }
        }
        CheckStep(g);
    }
};

// Keep vehicles inside [dMin, R] of their RSU, reflecting at the edges.
void Reflect(Ptr<ConstantVelocityMobilityModel> m, double rsuX, double dMin, double R)
{
    Vector p = m->GetPosition();
    Vector v = m->GetVelocity();
    double d = p.x - rsuX;
    double sgn = d >= 0 ? 1.0 : -1.0;
    double ad = std::abs(d);
    if ((ad > R && v.x * sgn > 0) || (ad < dMin && v.x * sgn < 0))
    {
        m->SetVelocity(Vector(-v.x, v.y, v.z));
    }
    Simulator::Schedule(Seconds(0.1), &Reflect, m, rsuX, dMin, R);
}

} // namespace

int
main(int argc, char* argv[])
{
    std::string trace, outPath = "replay.csv";
    uint32_t nRsu = 2, pool = 5, payload = 177245, seed = 1;
    double R = 400.0, pathLossExp = 2.7, speedMin = 15, speedMax = 60, stepTimeout = 30.0;
    double txPowerDbm = 23.0;
    std::string rate = "OfdmRate6MbpsBW10MHz";

    CommandLine cmd(__FILE__);
    cmd.AddValue("trace", "Input trace CSV", trace);
    cmd.AddValue("out", "Output CSV", outPath);
    cmd.AddValue("nRsu", "Number of RSUs", nRsu);
    cmd.AddValue("pool", "Vehicles (discriminators) per RSU", pool);
    cmd.AddValue("payload", "Bytes per message", payload);
    cmd.AddValue("seed", "RNG run", seed);
    cmd.AddValue("cellRadius", "RSU coverage radius (m)", R);
    cmd.AddValue("pathLossExp", "Log-distance exponent", pathLossExp);
    cmd.AddValue("speedMin", "Min speed (m/s)", speedMin);
    cmd.AddValue("speedMax", "Max speed (m/s)", speedMax);
    cmd.AddValue("stepTimeout", "Synchronisation step timeout (s)", stepTimeout);
    cmd.AddValue("txPower", "Transmit power (dBm)", txPowerDbm);
    cmd.AddValue("rate", "802.11p data mode", rate);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(12345);
    RngSeedManager::SetRun(seed);

    Replay rp;
    g_replay = &rp;
    rp.nRsu = nRsu;
    rp.pool = pool;
    rp.payload = payload;
    rp.stepTimeout = stepTimeout;

    // ---- trace ------------------------------------------------------------
    std::ifstream in(trace);
    NS_ABORT_MSG_IF(!in, "cannot open trace " << trace);
    std::string line;
    std::getline(in, line); // header
    while (std::getline(in, line))
    {
        if (line.empty())
        {
            continue;
        }
        std::stringstream ss(line);
        std::string f[5];
        for (int i = 0; i < 5; ++i)
        {
            std::getline(ss, f[i], ',');
        }
        TraceRow r;
        r.rsu = std::stoul(f[0]);
        r.round = std::stoul(f[1]);
        r.steps = std::max<uint32_t>(1, std::stoul(f[2]));
        auto parse = [](const std::string& s, std::vector<uint32_t>& v) {
            std::stringstream t(s);
            uint32_t x;
            while (t >> x)
            {
                v.push_back(x);
            }
        };
        parse(f[3], r.down);
        parse(f[4], r.up);
        NS_ABORT_MSG_IF(r.rsu >= nRsu, "trace rsu out of range");
        rp.rows[r.rsu].push_back(r);
    }

    // ---- nodes, channel ---------------------------------------------------
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(1400));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(1 << 20));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(1 << 20));
    Config::SetDefault("ns3::ArpCache::PendingQueueSize", UintegerValue(64));

    rp.rsus.Create(nRsu);
    rp.vehicles.Create(nRsu * pool);
    NodeContainer all(rp.rsus, rp.vehicles);

    // Same channel construction as mdwgan-comm.cc (see the comments there).
    YansWifiChannelHelper channel;
    channel.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
    channel.AddPropagationLoss("ns3::LogDistancePropagationLossModel",
                               "Exponent", DoubleValue(pathLossExp),
                               "ReferenceDistance", DoubleValue(1.0),
                               "ReferenceLoss", DoubleValue(47.86));
    YansWifiPhyHelper phy;
    phy.SetChannel(channel.Create());
    phy.Set("TxPowerStart", DoubleValue(txPowerDbm));
    phy.Set("TxPowerEnd", DoubleValue(txPowerDbm));

    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211p);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode", StringValue(rate),
                                 "ControlMode", StringValue("OfdmRate6MbpsBW10MHz"));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");
    NetDeviceContainer devs = wifi.Install(phy, mac, all);

    // ---- mobility -----------------------------------------------------------
    MobilityHelper fixed;
    fixed.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    fixed.Install(rp.rsus);
    for (uint32_t g = 0; g < nRsu; ++g)
    {
        rp.rsus.Get(g)->GetObject<MobilityModel>()->SetPosition(Vector(g * 2 * R, 0, 10));
    }
    MobilityHelper mv;
    mv.SetMobilityModel("ns3::ConstantVelocityMobilityModel");
    mv.Install(rp.vehicles);
    Ptr<UniformRandomVariable> u = CreateObject<UniformRandomVariable>();
    for (uint32_t g = 0; g < nRsu; ++g)
    {
        double rx = g * 2 * R;
        for (uint32_t j = 0; j < pool; ++j)
        {
            auto m = rp.vehicles.Get(g * pool + j)->GetObject<ConstantVelocityMobilityModel>();
            double side = u->GetValue() < 0.5 ? -1.0 : 1.0;
            double d = u->GetValue(5.0, R);
            double sp = u->GetValue(speedMin, speedMax) * (u->GetValue() < 0.5 ? -1.0 : 1.0);
            m->SetPosition(Vector(rx + side * d, 3.5 * (j % 4), 1.5));
            m->SetVelocity(Vector(sp, 0, 0));
            Simulator::Schedule(Seconds(0.1), &Reflect, m, rx, 5.0, R);
        }
    }

    // ---- IP ---------------------------------------------------------------
    InternetStackHelper ip;
    ip.Install(all);
    Ipv4AddressHelper a;
    a.SetBase("10.1.0.0", "255.255.0.0");
    Ipv4InterfaceContainer ifs = a.Assign(devs);
    for (uint32_t g = 0; g < nRsu; ++g)
    {
        rp.rsuAddr.push_back(ifs.GetAddress(g));
    }
    for (uint32_t v = 0; v < nRsu * pool; ++v)
    {
        rp.vehAddr.push_back(ifs.GetAddress(nRsu + v));
    }
    for (uint32_t i = 0; i < all.GetN(); ++i)
    {
        rp.Listen(all.Get(i));
    }

    rp.out.open(outPath);
    rp.out << "rsu,round,steps,latency_s,down_exp,down_ok,up_exp,up_ok,timed_out_steps\n";
    rp.st.resize(nRsu);
    for (uint32_t g = 0; g < nRsu; ++g)
    {
        Simulator::Schedule(Seconds(1.0), &Replay::StartRsu, &rp, g);
    }

    // Stop when every RSU has finished its trace.
    std::function<void()> watch = [&]() {
        bool all_done = true;
        for (auto& s : rp.st)
        {
            all_done &= s.done;
        }
        if (all_done)
        {
            Simulator::Stop();
        }
        else
        {
            Simulator::Schedule(Seconds(1.0), watch);
        }
    };
    Simulator::Schedule(Seconds(2.0), watch);
    Simulator::Run();
    Simulator::Destroy();
    rp.out.close();
    return 0;
}
