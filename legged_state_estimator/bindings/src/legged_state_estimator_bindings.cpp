#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pinocchio/fwd.hpp>  // Forward declarations for Pinocchio
#include <pinocchio/multibody/fwd.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/spatial/fwd.hpp>
#include <pinocchio/spatial/se3.hpp>
// #include <pinocchio/bindings/python/multibody/joint/joint.hpp>
#include <pinocchio/multibody/data.hpp>
#include "legged_state_estimator/contact_estimator.hpp"
#include "legged_state_estimator/legged_state_estimator.hpp"
#include "legged_state_estimator/legged_state_estimator_settings.hpp"
#include "legged_state_estimator/robot_model.hpp"
#include "legged_state_estimator/inekf/noise_params.hpp"
#include "legged_state_estimator/inekf/lie_group.hpp"
#include "legged_state_estimator/inekf/inekf.hpp"
#include "legged_state_estimator/inekf/inekf_state.hpp"

namespace py = pybind11;
using namespace legged_state_estimator;

PYBIND11_MODULE(LeggedStateEstimator, m) {
    // Register the pinocchio::ReferenceFrame enum
    py::enum_<pinocchio::ReferenceFrame>(m, "ReferenceFrame")
        .value("LOCAL", pinocchio::ReferenceFrame::LOCAL)
        .value("WORLD", pinocchio::ReferenceFrame::WORLD)
        .value("LOCAL_WORLD_ALIGNED", pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED)
        .export_values();

    // Bind NoiseParams class
    py::class_<NoiseParams>(m, "NoiseParams")
        .def(py::init<>())
        .def("setGyroscopeNoise", py::overload_cast<const double>(&NoiseParams::setGyroscopeNoise))
        .def("setGyroscopeNoise", py::overload_cast<const Eigen::Vector3d&>(&NoiseParams::setGyroscopeNoise))
        .def("setGyroscopeNoise", py::overload_cast<const Eigen::Matrix3d&>(&NoiseParams::setGyroscopeNoise))
        .def("setAccelerometerNoise", py::overload_cast<const double>(&NoiseParams::setAccelerometerNoise))
        .def("setAccelerometerNoise", py::overload_cast<const Eigen::Vector3d&>(&NoiseParams::setAccelerometerNoise))
        .def("setAccelerometerNoise", py::overload_cast<const Eigen::Matrix3d&>(&NoiseParams::setAccelerometerNoise))
        .def("setGyroscopeBiasNoise", py::overload_cast<const double>(&NoiseParams::setGyroscopeBiasNoise))
        .def("setGyroscopeBiasNoise", py::overload_cast<const Eigen::Vector3d&>(&NoiseParams::setGyroscopeBiasNoise))
        .def("setGyroscopeBiasNoise", py::overload_cast<const Eigen::Matrix3d&>(&NoiseParams::setGyroscopeBiasNoise))
        .def("setAccelerometerBiasNoise", py::overload_cast<const double>(&NoiseParams::setAccelerometerBiasNoise))
        .def("setAccelerometerBiasNoise", py::overload_cast<const Eigen::Vector3d&>(&NoiseParams::setAccelerometerBiasNoise))
        .def("setAccelerometerBiasNoise", py::overload_cast<const Eigen::Matrix3d&>(&NoiseParams::setAccelerometerBiasNoise))
        .def("setContactNoise", py::overload_cast<const double>(&NoiseParams::setContactNoise))
        .def("setContactNoise", py::overload_cast<const Eigen::Vector3d&>(&NoiseParams::setContactNoise))
        .def("setContactNoise", py::overload_cast<const Eigen::Matrix3d&>(&NoiseParams::setContactNoise))
        .def("getGyroscopeCov", &NoiseParams::getGyroscopeCov, py::return_value_policy::reference_internal)
        .def("getAccelerometerCov", &NoiseParams::getAccelerometerCov, py::return_value_policy::reference_internal)
        .def("getGyroscopeBiasCov", &NoiseParams::getGyroscopeBiasCov, py::return_value_policy::reference_internal)
        .def("getAccelerometerBiasCov", &NoiseParams::getAccelerometerBiasCov, py::return_value_policy::reference_internal)
        .def("getContactCov", &NoiseParams::getContactCov, py::return_value_policy::reference_internal)
        .def_property("gyro_cov", &NoiseParams::getGyroscopeCov,
                static_cast<void (NoiseParams::*)(const Eigen::Matrix3d&)>(&NoiseParams::setGyroscopeNoise))
        .def_property("accel_cov", &NoiseParams::getAccelerometerCov,
                    static_cast<void (NoiseParams::*)(const Eigen::Matrix3d&)>(&NoiseParams::setAccelerometerNoise))
        .def_property("gyro_bias_cov", &NoiseParams::getGyroscopeBiasCov,
                    static_cast<void (NoiseParams::*)(const Eigen::Matrix3d&)>(&NoiseParams::setGyroscopeBiasNoise))
        .def_property("accel_bias_cov", &NoiseParams::getAccelerometerBiasCov,
                    static_cast<void (NoiseParams::*)(const Eigen::Matrix3d&)>(&NoiseParams::setAccelerometerBiasNoise))
        .def_property("contact_cov", &NoiseParams::getContactCov,
                    static_cast<void (NoiseParams::*)(const Eigen::Matrix3d&)>(&NoiseParams::setContactNoise));

    // Bind ContactEstimatorSettings class
    py::class_<ContactEstimatorSettings>(m, "ContactEstimatorSettings")
        .def(py::init<>())
        .def_readwrite("beta0", &ContactEstimatorSettings::beta0)
        .def_readwrite("beta1", &ContactEstimatorSettings::beta1)
        .def_readwrite("contact_force_covariance_alpha", &ContactEstimatorSettings::contact_force_covariance_alpha)
        .def_readwrite("contact_probability_threshold", &ContactEstimatorSettings::contact_probability_threshold);

    // Bind LeggedStateEstimatorSettings class
    py::class_<LeggedStateEstimatorSettings>(m, "LeggedStateEstimatorSettings")
        .def(py::init<>())
        .def_static("UnitreeA1", &LeggedStateEstimatorSettings::UnitreeA1)
        .def_readwrite("urdf_path", &LeggedStateEstimatorSettings::urdf_path)
        .def_readwrite("imu_frame", &LeggedStateEstimatorSettings::imu_frame)
        .def_readwrite("contact_frames", &LeggedStateEstimatorSettings::contact_frames)
        .def_readwrite("contact_estimator_settings", &LeggedStateEstimatorSettings::contact_estimator_settings)
        .def_readwrite("inekf_noise_params", &LeggedStateEstimatorSettings::inekf_noise_params)
        .def_readwrite("dynamic_contact_estimation", &LeggedStateEstimatorSettings::dynamic_contact_estimation)
        .def_readwrite("contact_position_noise", &LeggedStateEstimatorSettings::contact_position_noise)
        .def_readwrite("contact_rotation_noise", &LeggedStateEstimatorSettings::contact_rotation_noise)
        .def_readwrite("sampling_time", &LeggedStateEstimatorSettings::sampling_time)
        .def_readwrite("lpf_gyro_accel_cutoff_frequency", &LeggedStateEstimatorSettings::lpf_gyro_accel_cutoff_frequency)
        .def_readwrite("lpf_lin_accel_cutoff_frequency", &LeggedStateEstimatorSettings::lpf_lin_accel_cutoff_frequency)
        .def_readwrite("lpf_dqJ_cutoff_frequency", &LeggedStateEstimatorSettings::lpf_dqJ_cutoff_frequency)
        .def_readwrite("lpf_ddqJ_cutoff_frequency", &LeggedStateEstimatorSettings::lpf_ddqJ_cutoff_frequency)
        .def_readwrite("lpf_tauJ_cutoff_frequency", &LeggedStateEstimatorSettings::lpf_tauJ_cutoff_frequency);

    // Bind RobotModel class
    py::class_<RobotModel>(m, "RobotModel")
        .def(py::init<const std::string&, const std::string&, const std::vector<std::string>&>())
        .def("updateLegKinematics", py::overload_cast<const Eigen::VectorXd&, const pinocchio::ReferenceFrame>(&RobotModel::updateLegKinematics), py::arg("qJ"), py::arg("rf") = pinocchio::ReferenceFrame::LOCAL)
        .def("updateKinematics", py::overload_cast<const Eigen::Vector3d&, const Eigen::Vector4d&, const Eigen::VectorXd&, const pinocchio::ReferenceFrame>(&RobotModel::updateKinematics), py::arg("base_pos"), py::arg("base_quat"), py::arg("qJ"), py::arg("rf") = pinocchio::ReferenceFrame::LOCAL)
        .def("updateDynamics", &RobotModel::updateDynamics)
        .def("getBasePosition", &RobotModel::getBasePosition)
        .def("getBaseRotation", &RobotModel::getBaseRotation)
        .def("getContactPosition", &RobotModel::getContactPosition)
        .def("getContactRotation", &RobotModel::getContactRotation)
        .def("getContactJacobian", &RobotModel::getContactJacobian)
        .def("getJointContactJacobian", &RobotModel::getJointContactJacobian)
        .def("getInverseDynamics", &RobotModel::getInverseDynamics)
        .def("getJointInverseDynamics", &RobotModel::getJointInverseDynamics)
        .def("getContactFrames", &RobotModel::getContactFrames)
        .def("nq", &RobotModel::nq)
        .def("nv", &RobotModel::nv)
        .def("nJ", &RobotModel::nJ)
        .def("numContacts", &RobotModel::numContacts);

    // Bind ContactEstimator class
    py::class_<ContactEstimator>(m, "ContactEstimator")
        .def(py::init<const RobotModel&, const ContactEstimatorSettings&>())
        .def("reset", &ContactEstimator::reset)
        .def("update", &ContactEstimator::update)
        .def("setParameters", &ContactEstimator::setParameters)
        .def("getContactState", &ContactEstimator::getContactState)
        .def("getContactProbability", &ContactEstimator::getContactProbability)
        .def("getContactForceCovariance", &ContactEstimator::getContactForceCovariance)
        .def("getContactForceEstimate", &ContactEstimator::getContactForceEstimate)
        .def("getNormalContactForceEstimate", &ContactEstimator::getNormalContactForceEstimate)
        .def("getContactSurfaceNormal", &ContactEstimator::getContactSurfaceNormal)
        .def("setContactSurfaceNormal", &ContactEstimator::setContactSurfaceNormal)
        .def("__repr__", [](const ContactEstimator &e) {
            std::ostringstream oss;
            e.disp(oss);  // Assuming disp is implemented correctly
            return oss.str();
        });

    // Bind InEKFState class
    py::class_<InEKFState>(m, "InEKFState")
        .def(py::init<>())
        .def(py::init<const Eigen::MatrixXd&>())
        .def(py::init<const Eigen::MatrixXd&, const Eigen::VectorXd&>())
        .def(py::init<const Eigen::MatrixXd&, const Eigen::VectorXd&, const Eigen::MatrixXd&>())
        .def("getX", &InEKFState::getX, py::return_value_policy::reference_internal)
        .def("getTheta", &InEKFState::getTheta, py::return_value_policy::reference_internal)
        .def("getP", &InEKFState::getP, py::return_value_policy::reference_internal)
        .def("getRotation", &InEKFState::getRotation, py::return_value_policy::reference_internal)
        .def("getVelocity", &InEKFState::getVelocity, py::return_value_policy::reference_internal)
        .def("getPosition", &InEKFState::getPosition, py::return_value_policy::reference_internal)
        .def("getVector", &InEKFState::getVector, py::return_value_policy::reference_internal)
        .def("getGyroscopeBias", &InEKFState::getGyroscopeBias, py::return_value_policy::reference_internal)
        .def("getAccelerometerBias", &InEKFState::getAccelerometerBias, py::return_value_policy::reference_internal)
        .def("getRotationCovariance", &InEKFState::getRotationCovariance, py::return_value_policy::reference_internal)
        .def("getVelocityCovariance", &InEKFState::getVelocityCovariance, py::return_value_policy::reference_internal)
        .def("getPositionCovariance", &InEKFState::getPositionCovariance, py::return_value_policy::reference_internal)
        .def("getGyroscopeBiasCovariance", &InEKFState::getGyroscopeBiasCovariance, py::return_value_policy::reference_internal)
        .def("getAccelerometerBiasCovariance", &InEKFState::getAccelerometerBiasCovariance, py::return_value_policy::reference_internal)
        .def("dimX", &InEKFState::dimX)
        .def("dimTheta", &InEKFState::dimTheta)
        .def("dimP", &InEKFState::dimP)
        .def("getStateType", &InEKFState::getStateType)
        .def("getWorldX", &InEKFState::getWorldX)
        .def("getWorldRotation", &InEKFState::getWorldRotation)
        .def("getWorldVelocity", &InEKFState::getWorldVelocity)
        .def("getWorldPosition", &InEKFState::getWorldPosition)
        .def("getBodyX", &InEKFState::getBodyX)
        .def("getBodyRotation", &InEKFState::getBodyRotation)
        .def("getBodyVelocity", &InEKFState::getBodyVelocity)
        .def("getBodyPosition", &InEKFState::getBodyPosition)
        .def("setX", &InEKFState::setX)
        .def("setTheta", &InEKFState::setTheta)
        .def("setP", &InEKFState::setP)
        .def("setRotation", &InEKFState::setRotation)
        .def("setVelocity", &InEKFState::setVelocity)
        .def("setPosition", &InEKFState::setPosition)
        .def("setGyroscopeBias", &InEKFState::setGyroscopeBias)
        .def("setAccelerometerBias", &InEKFState::setAccelerometerBias)
        .def("setRotationCovariance", &InEKFState::setRotationCovariance)
        .def("setVelocityCovariance", &InEKFState::setVelocityCovariance)
        .def("setPositionCovariance", &InEKFState::setPositionCovariance)
        .def("setGyroscopeBiasCovariance", &InEKFState::setGyroscopeBiasCovariance)
        .def("setAccelerometerBiasCovariance", &InEKFState::setAccelerometerBiasCovariance)
        .def("copyDiagX", &InEKFState::copyDiagX)
        .def("copyDiagXinv", &InEKFState::copyDiagXinv)
        .def("calcXinv", &InEKFState::calcXinv)
        .def("__repr__", [](const InEKFState &s) {
            std::ostringstream oss;
            oss << s;
            return oss.str();
        });

    // Bind InEKF class
    py::class_<InEKF>(m, "InEKF")
        .def(py::init<>())
        .def(py::init<const NoiseParams&>())
        .def(py::init<const InEKFState&>())
        .def(py::init<const InEKFState&, const NoiseParams&>())
        .def(py::init<const InEKFState&, const NoiseParams&, const ErrorType>())

        // Expose InEKFState functions
        .def("getX", &InEKF::getX)
        .def("getTheta", &InEKF::getTheta)
        .def("getP", &InEKF::getP)
        .def("setX", &InEKF::setX)
        .def("setTheta", &InEKF::setTheta)
        .def("setP", &InEKF::setP)
        .def("getRotation", &InEKF::getRotation)
        .def("getVelocity", &InEKF::getVelocity)
        .def("getPosition", &InEKF::getPosition)
        .def("setRotation", &InEKF::setRotation)
        .def("setVelocity", &InEKF::setVelocity)
        .def("setPosition", &InEKF::setPosition)
        
        .def("clear", &InEKF::clear)
        .def("getErrorType", &InEKF::getErrorType)
        .def("getState", &InEKF::getState, py::return_value_policy::reference_internal)
        .def("setState", &InEKF::setState)
        .def("getNoiseParams", &InEKF::getNoiseParams, py::return_value_policy::reference_internal)
        .def("setNoiseParams", &InEKF::setNoiseParams)
        .def("getPriorLandmarks", &InEKF::getPriorLandmarks, py::return_value_policy::reference_internal)
        .def("setPriorLandmarks", &InEKF::setPriorLandmarks)
        .def("getEstimatedLandmarks", &InEKF::getEstimatedLandmarks, py::return_value_policy::reference_internal)
        .def("getEstimatedContactPositions", &InEKF::getEstimatedContactPositions, py::return_value_policy::reference_internal)
        .def("setContacts", &InEKF::setContacts)
        .def("getContacts", &InEKF::getContacts, py::return_value_policy::reference_internal)
        .def("setMagneticField", &InEKF::setMagneticField)
        .def("getMagneticField", &InEKF::getMagneticField, py::return_value_policy::reference_internal)
        .def("StateTransitionMatrix", &InEKF::StateTransitionMatrix)
        .def("DiscreteNoiseMatrix", &InEKF::DiscreteNoiseMatrix)
        .def("Propagate", py::overload_cast<const Eigen::Vector3d&, const Eigen::Vector3d&, double>(&InEKF::Propagate))
        .def("Propagate", py::overload_cast<const Eigen::Matrix<double,6,1>&, double>(&InEKF::Propagate))
        .def("CorrectRightInvariant", 
            py::overload_cast<const Eigen::MatrixXd&, const Eigen::MatrixXd&, const Eigen::MatrixXd&>(&InEKF::CorrectRightInvariant))
        .def("CorrectLeftInvariant", 
            py::overload_cast<const Eigen::MatrixXd&, const Eigen::MatrixXd&, const Eigen::MatrixXd&>(&InEKF::CorrectLeftInvariant))
        .def("CorrectKinematics", py::overload_cast<const vectorKinematics&>(&InEKF::CorrectKinematics))
        .def("CorrectLandmarks", py::overload_cast<const vectorLandmarks&>(&InEKF::CorrectLandmarks))
        .def("KeepLandmarks", py::overload_cast<const std::vector<int>&>(&InEKF::KeepLandmarks))
        .def("CorrectMagnetometer", py::overload_cast<const Eigen::Vector3d&, const Eigen::Matrix3d&>(&InEKF::CorrectMagnetometer))
        .def("CorrectPosition", py::overload_cast<const Eigen::Vector3d&, const Eigen::Matrix3d&, const Eigen::Vector3d&>(&InEKF::CorrectPosition))
        .def("CorrectContactPosition", py::overload_cast<int, const Eigen::Vector3d&, const Eigen::Matrix3d&, const Eigen::Vector3d&>(&InEKF::CorrectContactPosition))

        .def("__repr__", [](const InEKF &e) {
            std::ostringstream oss;
            oss << "InEKF(State: " << e.getState() << ")";
            return oss.str();
        });

    // Bind LeggedStateEstimator class
    py::class_<LeggedStateEstimator>(m, "LeggedStateEstimator")
        .def(py::init<const LeggedStateEstimatorSettings&>())
        .def("init", py::overload_cast<const Eigen::Vector3d&, const Eigen::Vector4d&, const Eigen::Vector3d&, const Eigen::Vector3d&, const Eigen::Vector3d&>(&LeggedStateEstimator::init))
        .def("update", &LeggedStateEstimator::update)
        .def("getBasePositionEstimate", &LeggedStateEstimator::getBasePositionEstimate)
        .def("getBaseRotationEstimate", &LeggedStateEstimator::getBaseRotationEstimate)
        .def("getBaseQuaternionEstimate", &LeggedStateEstimator::getBaseQuaternionEstimate)
        .def("getBaseLinearVelocityEstimateWorld", &LeggedStateEstimator::getBaseLinearVelocityEstimateWorld)
        .def("getBasePositionPropagate", &LeggedStateEstimator::getBasePositionPropagate)
        .def("getBaseQuaternionPropagate", &LeggedStateEstimator::getBaseQuaternionPropagate)
        .def("getBaseLinearVelocityPropagateWorld", &LeggedStateEstimator::getBaseLinearVelocityPropagateWorld)
        .def("getBaseLinearVelocityEstimateLocal", &LeggedStateEstimator::getBaseLinearVelocityEstimateLocal)
        .def("getBaseAngularVelocityEstimateWorld", &LeggedStateEstimator::getBaseAngularVelocityEstimateWorld)
        .def("getBaseAngularVelocityEstimateLocal", &LeggedStateEstimator::getBaseAngularVelocityEstimateLocal)
        .def("getIMUGyroBiasEstimate", &LeggedStateEstimator::getIMUGyroBiasEstimate)
        .def("getIMULinearAccelerationBiasEstimate", &LeggedStateEstimator::getIMULinearAccelerationBiasEstimate)
        .def("getJointVelocityEstimate", &LeggedStateEstimator::getJointVelocityEstimate)
        .def("getJointAccelerationEstimate", &LeggedStateEstimator::getJointAccelerationEstimate)
        .def("getJointTorqueEstimate", &LeggedStateEstimator::getJointTorqueEstimate)
        .def("getContactPosition", &LeggedStateEstimator::getContactPosition)
        .def("getContactEstimator", &LeggedStateEstimator::getContactEstimator)
        .def("getSettings", &LeggedStateEstimator::getSettings)
        .def("getInEKF", static_cast<const InEKF& (LeggedStateEstimator::*)() const>(&LeggedStateEstimator::getInEKF), py::return_value_policy::reference_internal)
        .def_property_readonly("base_position_estimate", &LeggedStateEstimator::getBasePositionEstimate)
        .def_property_readonly("base_rotation_estimate", &LeggedStateEstimator::getBaseRotationEstimate)
        .def_property_readonly("base_quaternion_estimate", &LeggedStateEstimator::getBaseQuaternionEstimate)
        .def_property_readonly("base_linear_velocity_estimate_world", &LeggedStateEstimator::getBaseLinearVelocityEstimateWorld)
        .def_property_readonly("base_position_propagate", &LeggedStateEstimator::getBasePositionPropagate)
        .def_property_readonly("base_quaternion_propagate", &LeggedStateEstimator::getBaseQuaternionPropagate)
        .def_property_readonly("base_linear_velocity_propagate_world", &LeggedStateEstimator::getBaseLinearVelocityPropagateWorld)
        .def_property_readonly("base_linear_velocity_estimate_local", &LeggedStateEstimator::getBaseLinearVelocityEstimateLocal)
        .def_property_readonly("base_angular_velocity_estimate_world", &LeggedStateEstimator::getBaseAngularVelocityEstimateWorld)
        .def_property_readonly("base_angular_velocity_estimate_local", &LeggedStateEstimator::getBaseAngularVelocityEstimateLocal)
        .def_property_readonly("imu_gyro_bias_estimate", &LeggedStateEstimator::getIMUGyroBiasEstimate)
        .def_property_readonly("imu_linear_acceleration_bias_estimate", &LeggedStateEstimator::getIMULinearAccelerationBiasEstimate)
        .def_property_readonly("joint_velocity_estimate", &LeggedStateEstimator::getJointVelocityEstimate)
        .def_property_readonly("joint_acceleration_estimate", &LeggedStateEstimator::getJointAccelerationEstimate)
        .def_property_readonly("joint_torque_estimate", &LeggedStateEstimator::getJointTorqueEstimate)
        .def("get_contact_estimator", &LeggedStateEstimator::getContactEstimator)
        .def("get_settings", &LeggedStateEstimator::getSettings)
        .def("__repr__", [](const LeggedStateEstimator &e) {
            std::ostringstream oss;
            oss << "LeggedStateEstimator: (Base Position: " << e.getBasePositionEstimate().transpose()
                << ", Base Quaternion: " << e.getBaseQuaternionEstimate().transpose() << ")";
            return oss.str();
        });
}
