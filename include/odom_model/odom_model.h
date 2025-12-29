// odom_model - 里程计观测模型库
// 依赖: Eigen, Sophus, glog

#ifndef ODOM_MODEL_ODOM_MODEL_H
#define ODOM_MODEL_ODOM_MODEL_H

#include <deque>
#include <memory>
#include <mutex>
#include <string>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "Sophus/so3.hpp"

namespace odom_model {

// 常量定义
static constexpr int kStateDim = 23;
static constexpr int kObsDim = 4;

// 基础类型定义
using Vec2d = Eigen::Vector2d;
using Vec3d = Eigen::Vector3d;
using Mat2d = Eigen::Matrix2d;
using Mat3d = Eigen::Matrix3d;
using SO3 = Sophus::SO3d;

struct IMU {
    double timestamp = 0;
    Vec3d angular_velocity = Vec3d::Zero();
    Vec3d linear_acceleration = Vec3d::Zero();
};
using IMUPtr = std::shared_ptr<IMU>;

struct Odom {
    double timestamp = 0;
    Vec3d linear = Vec3d::Zero();
    Vec3d angular = Vec3d::Zero();
};
using OdomPtr = std::shared_ptr<Odom>;

struct NavState {
    SO3 rot_;
    Vec3d vel_ = Vec3d::Zero();
    Vec3d bg_ = Vec3d::Zero();

    NavState() = default;
    NavState(const SO3& rot, const Vec3d& vel, const Vec3d& bg)
        : rot_(rot), vel_(vel), bg_(bg) {}
};

namespace math {

/// 斜对称矩阵
Mat3d skew(const Vec3d& v);

}  // namespace math

/// 里程计观测模型处理器
/// 状态布局(23维): [pos, rot, ext_R, ext_t, vel, bg, ba, g]
class OdomObservationModelProcessor {
public:
    static constexpr int STATE_DIM = kStateDim;
    static constexpr int OBS_DIM = kObsDim;

    struct ObservationResult {
        bool valid = true;
        Eigen::Matrix<double, OBS_DIM, 1> residual;
        Eigen::Matrix<double, OBS_DIM, STATE_DIM> jacobian;
        Eigen::Matrix<double, OBS_DIM, OBS_DIM> R;

        ObservationResult();
    };

    struct Options {
        double sigma_vx = 0.020;
        double sigma_vy = 0.010;
        double sigma_vz = 0.010;
        double sigma_wx = 0.300;
    };

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    OdomObservationModelProcessor() : OdomObservationModelProcessor(Options()) {}
    explicit OdomObservationModelProcessor(const Options& options);
    ~OdomObservationModelProcessor() = default;

    void compute(const NavState& state, 
                 const OdomPtr& encoder,
                 const std::deque<IMUPtr>& imu_buffer,
                 ObservationResult& result);

    /// IMU角速度插值
    static Vec3d interpolateGyro(double timestamp, const std::deque<IMUPtr>& imu_buffer);

    void setOptions(const Options& options);
    const Options& getOptions() const;

private:
    void computeUnsafeWithGyro(const NavState& state, const OdomPtr& encoder,
                               const Vec3d& imu_gyro_interp, ObservationResult& result);

    Options options_;
    static const Vec3d kUnitX, kUnitY, kUnitZ;
};

// ESKF 更新器相关结构
struct UpdateOptions {
    Eigen::Vector4d obs_mask;
    double nis_warn_threshold;
    double sigma_vx;
    double sigma_vy;
    double sigma_vz;
    double sigma_wx;

    UpdateOptions();

    /// 构建观测噪声协方差矩阵
    Eigen::Matrix4d buildR() const;
};

/// @brief 处理接口
struct UpdateResult {
    bool valid = false;
    Eigen::Matrix<double, kStateDim, 1> dx;
    Eigen::Matrix<double, kStateDim, kObsDim> K;
    Eigen::Matrix<double, kStateDim, kStateDim> K_H;
    Eigen::Matrix4d S;
    double nis = 0.0;

    UpdateResult();
};

struct SO3StateDesc { int idx; };
struct S2StateDesc { int idx; };

/// A矩阵 (SO3指数映射的Jacobian)
Mat3d A_matrix(const Vec3d& v);

/// 计算卡尔曼增益和误差状态
bool computeKalmanGain(const Eigen::Matrix<double, kObsDim, kStateDim>& jacobian,
                       const Eigen::Vector4d& residual,
                       const Eigen::Matrix<double, kStateDim, kStateDim>& P,
                       UpdateResult& result,
                       const UpdateOptions& options = UpdateOptions());

}  // namespace odom_model

#endif  // ODOM_MODEL_ODOM_MODEL_H
