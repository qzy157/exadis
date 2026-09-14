/*---------------------------------------------------------------------------
 *
 *	ExaDiS
 *
 *	Nicolas Bertin
 *	bertin1@llnl.gov
 *
 *-------------------------------------------------------------------------*/

#pragma once
#ifndef EXADIS_MOBILITY_FCC0_H
#define EXADIS_MOBILITY_FCC0_H

#include "mobility.h"

namespace ExaDiS {//标准头文件保护 + 引入迁移律基类，所有东西放进 ExaDiS 命名空间

/*---------------------------------------------------------------------------
 *
 *    Class:        MobilityFCC0
 *
 *-------------------------------------------------------------------------*/
struct MobilityFCC0
{
    bool non_linear = false;//non_linear = false：标志位，告诉时间积分器"这是线性律"。积分器据此可以用一些只对线性律成立的捷径（比如某些隐式/子循环求解里假设 v 对 f 线性）。
    double Medge, Mscrew;//Medge, Mscrew：FCC0 迁移律的两个参数，分别对应边缘位错和螺位错的迁移率。单位是 m^2/(Pa·s)。
    double vmax, vscale;//vmax, vscale：vmax 是速度上限，vscale 是速度缩放因子。vscale 用于将计算得到的速度转换为 m/s。
    
    struct Params {
        double Medge = -1.0, Mscrew = -1.0;
        double vmax = -1.0;
        Params() = default;
        Params(double _Medge, double _Mscrew, double _vmax=-1.0) {
            Medge = _Medge;
            Mscrew = _Mscrew;
            vmax = _vmax;
        }//三个默认值都设成 -1.0 作哨兵值（后面构造函数用它判断"是否漏填"）。第一个构造函数是默认，第二个是 C++ 侧直接按位置传参（vmax 可选）。
        Params(Dict paramslist) {
            for (auto const& [key, val] : paramslist) {
                std::string name = dict::get_key(key);
                if      (name == "Medge")  Medge  = dict::get_val<double>(val);
                else if (name == "Mscrew") Mscrew = dict::get_val<double>(val);
                else if (name == "vmax")   vmax   = dict::get_val<double>(val);
                else ExaDiS_fatal("Error: unknown MobilityFCC0 input parameter %s\n", name.c_str());
            }
        }//第三个构造函数从 Dict（对应 Python 侧传进来的参数字典）解析：遍历键值对，按名字匹配赋值；遇到不认识的键直接 ExaDiS_fatal 报错退出。这就是你在 Python 里写 mobility={"Medge":..., "Mscrew":..., "vmax":...} 时后台走的路径。
    };
    
    MobilityFCC0(System* system, Params& params)
    {
        if (system->crystal.type != FCC_CRYSTAL)
            ExaDiS_fatal("Error: MobilityFCC0 must be used with FCC crystal type\n");
        
        if (!system->crystal.use_glide_planes)
            ExaDiS_fatal("Error: MobilityFCC0 requires the use of glide planes\n");
        
        if (params.Medge < 0 || params.Mscrew < 0.0)
            ExaDiS_fatal("Error: invalid or missing MobilityFCC0 input parameter values\n");
        //三道校验：(1) 必须是 FCC 晶体；(2) 必须开启滑移面（因为整个约束逻辑依赖 segs[s].plane）；(3) Medge/Mscrew 必须被填过（还是 -1 说明漏填）。注意 vmax 没校验——它允许保持 -1，表示"不限速"。
        Medge  = params.Medge;
        Mscrew = params.Mscrew;
        vmax   = params.vmax;
        vscale = system->params.burgmag; //vscale (convert factor from m/s) 拷贝参数。vscale = burgmag（Burgers 矢量模，单位 m）——ExaDiS 内部用缩放单位，vmax 是以物理 m/s 给的，限速时要用这个因子换算到内部单位。
    }
    
    template<class N>//template<class N>：对网络存储类型模板化，同一份代码适配不同后端。
    KOKKOS_INLINE_FUNCTION//KOKKOS_INLINE_FUNCTION：可在 GPU 设备端内联执行
    Vec3 node_velocity(System* system, N* net, const int& i, const Vec3& fi)//输入：系统、网络、节点索引 i、该节点合力 fi；输出：节点速度 Vec3。
    {
        auto nodes = net->get_nodes();
        auto segs = net->get_segs();
        auto conn = net->get_conn();
        auto cell = net->cell;
        
        Vec3 vi(0.0);//取出节点、段、连接关系三个视图和仿真元胞（做周期边界），速度初始化为零。
        
        int nconn = conn[i].num;
        if (nconn >= 2 && nodes[i].constraint != PINNED_NODE) {//如果该节点连接数 >= 2 且不是 PINNED_NODE（固定节点），才计算速度。PINNED_NODE 的速度始终为零。

            double eps = 1e-10;//eps = 1e-10：一个很小的数，用于判断段长度是否为零（避免除零）。
            
            Vec3 r1 = nodes[i].pos;//r1 = nodes[i].pos：取出节点 i 的位置。
            
            Vec3 norm[3], line;//最多存 3 个独立滑移面法向；line：线约束方向。
            int ngc = 0;//已找到的独立滑移面约束数
            int nlc = 0;//已找到的独立滑移线约束数
            Mat33 P = Mat33().eye();//P = Mat33().eye()：投影矩阵，初始化为单位矩阵。后续会根据约束条件修改 P，使其投影到允许的速度空间。
            
            int numNonZeroLenSegs = 0;//numNonZeroLenSegs：非零长度段计数
            double LtimesB = 0.0;//LtimesB：拖曳分母累加器（∑ L/M）
            for (int j = 0; j < nconn; j++) {

                int k = conn[i].node[j];//k：邻居节点索引
                Vec3 r2 = cell.pbc_position(r1, nodes[k].pos);//r2：邻居节点 k 的位置，经过周期边界条件映射到 r1 附近。
                Vec3 dr = r2-r1;//dr：节点 i 到邻居节点 k 的位移向量 段矢量
                double L = dr.norm();//L：段长度
                if (L < eps) continue;//如果段长度小于 eps，跳过该段（避免除零）。
                numNonZeroLenSegs++;//非零长度段计数加 1
                dr = 1.0/L * dr;//dr：段方向单位向量
                
                int s = conn[i].seg[j];//s：段索引
                int order = conn[i].order[j];//order：段方向（+1 或 -1），表示节点 i 在段 s 的哪一端。
                Vec3 burg = order*segs[s].burg;//burg：段 s 的 Burgers 矢量，乘以 order 以保证方向正确（从节点 i 指向节点 k）。
                double bMag = burg.norm();//bMag：Burgers 矢量模
                double dangle = 1.0 / bMag * fabs(dot(burg, dr));//dangle：段 Burgers 矢量在段方向 dr 上的投影长度，除以 bMag 得到归一化值，表示段的螺/边特性。dangle 越接近 1，说明段越螺；越接近 0，说明段越刃。
                
                double Mob = Medge+(Mscrew-Medge)*dangle;//Mob：段迁移率，根据 FCC0 迁移律公式计算。Medge + (Mscrew - Medge) * dangle，dangle 越大，Mob 越接近 Mscrew；dangle 越小，Mob 越接近 Medge。
                LtimesB += (L / Mob);//LtimesB：累加 ∑ (L / M)，用于后续计算节点速度的分母。
                
                // Glide constraints
                Vec3 plane = segs[s].plane.normalized();//plane：段 s 的滑移面法向，归一化。后续用于约束节点速度在滑移面内。
                Vec3 n = system->crystal.Rinv * plane;//n：将滑移面法向 plane 变换到晶体坐标系下，方便判断独立约束。
                Vec3 l(0.0);//l：线约束方向，初始化为零。后续会根据段 Burgers 矢量和段方向 dr 计算。
                if ((fabs(fabs(n.x) - fabs(n.y)) > 1e-4) ||
                    (fabs(fabs(n.y) - fabs(n.z)) > 1e-4)) {
                    l = dr; // not a {111} plane 判据：若三分量不等模（差 >1e-4），说明这不是 {111} 滑移面 → 把该段线方向 dr 存进 l，作为线约束。这处理的是结点段或非滑移面上的段：它们只能沿自身线方向动。是 {111} 面则 l 保持零，不添加线约束。
                }
                // Find independent glide constraints
                if (ngc < 3) {
                    for (int k = 0; k < ngc; k++)
                        plane = plane.orthogonalize(norm[k]);//plane = plane.orthogonalize(norm[k])：将当前段的滑移面法向 plane 正交化到已找到的独立滑移面法向 norm[k] 上，确保 plane 与已有约束独立。
                    if (plane.norm2() >= 0.05) {
                        plane = plane.normalized();
                        Mat33 Q = Mat33().eye() - outer(plane, plane);//Q = I - n*n^T：计算投影矩阵 Q，使速度投影到滑移面 plane 上。
                        P = Q * P;
                        norm[ngc++] = plane;
                    }//如果 plane 的模平方 >= 0.05，说明它与已有约束独立，归一化后更新投影矩阵 P，并把 plane 存进 norm[ngc]，ngc++。 效果：P 变成所有滑移面约束的交集投影。单个 {111} 面去掉 1 个自由度（速度必须在面内）。（注意内层 k 遮蔽了外层邻居索引 k，但外层 k 在此作用域内不再用，无害。）
                }
                // Find independent line constraints
                if (nlc < 2) {
                    if (nlc == 1)
                        l = l.orthogonalize(line);
                    if (l.norm2() >= 0.05) {
                        line = l.normalized();
                        nlc++;
                    }
                }//如果 nlc < 2，说明还没找到两个独立线约束。若已有一个线约束，则把当前段的线方向 l 正交化到已有线约束 line 上，确保独立。若 l 的模平方 >= 0.05，说明它与已有约束独立，归一化后存进 line，nlc++。最多允许两个独立线约束（因为三维空间最多有两个独立方向）。
            }
            LtimesB /= 2.0;//LtimesB /= 2.0：因为每条段在两个节点上都会被计算一次，所以除以 2 得到平均值。
            
            if (numNonZeroLenSegs > 0) {
                
                // Apply glide constraints
                if (nlc == 1) {
                    P = outer(line, line) * P;
                    for (int j = 0; j < ngc; j++)//如果有一个线约束，则把投影矩阵 P 投影到该线方向上（outer(line, line)），再应用滑移面约束 P。然后检查每个独立滑移面法向 norm[j] 是否与线方向 line 接近平行（点积绝对值 > 0.05），若是则把 P 置零，表示速度被完全约束。
                        if (fabs(dot(norm[j], line)) > 0.05) P.zero();
                } else if (nlc >= 2) {
                    P.zero();//如果有两个独立线约束，则速度被完全约束，P 置零。
                }
                
                // Zero-out tiny non-zero components due to round-off errors
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 3; k++)
                        if (fabs(P[j][k]) < 1e-10) P[j][k] = 0.0;//把 P 中小于 1e-10 的元素置零，避免数值误差导致的非零分量。
                
                // Compute nodal velocity
                vi = P * (1.0/LtimesB * fi);
                if (vmax > 0.0) 
                    apply_velocity_cap(vmax, vscale, vi);//vi = P · (fi / LtimesB)：先用逆拖曳把力转成"裸速度"，再投影到约束允许的子空间。这一步就是上一条消息里推的 v = M τ b 的离散实现。
            }
        }
        
        return vi;//返回速度，交给时间积分器做 x(t+dt) = x(t) + v·dt。
    }
    
    static constexpr const char* name = "MobilityFCC0";
};

namespace MobilityType {
    typedef MobilityLocal<MobilityFCC0> FCC_0;
}

} // namespace ExaDiS

EXADIS_MOBILITY(MobilityFCC0, FCC_0)

#endif
