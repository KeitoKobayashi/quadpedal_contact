#pragma once

#include "Types.h"
#include "param.h"
#include "FSM/BaseState.h"
#include "isaaclab/devices/keyboard/keyboard.h"
#include "unitree_joystick_dsl.hpp"

class FSMState : public BaseState
{
public:
    FSMState(int state, std::string state_string) 
    : BaseState(state, state_string) 
    {
        spdlog::info("Initializing State_{} ...", state_string);

        auto transitions = param::config["FSM"][state_string]["transitions"];

        if(transitions)
        {
            auto transition_map = transitions.as<std::map<std::string, std::string>>();

            for(auto it = transition_map.begin(); it != transition_map.end(); ++it)
            {
                std::string target_fsm = it->first;
                if(!FSMStringMap.right.count(target_fsm))
                {
                    spdlog::warn("FSM State_'{}' not found in FSMStringMap!", target_fsm);
                    continue;
                }

                int fsm_id = FSMStringMap.right.at(target_fsm);

                std::string condition = it->second;
                
                // キーボード専用の遷移処理に変更
                registered_checks.emplace_back(
                    std::make_pair(
                        [condition]()->bool{ return checkKeyboardCondition(condition); },
                        fsm_id
                    )
                );
            }
        }

        // register for all states
        registered_checks.emplace_back(
            std::make_pair(
                []()->bool{ return lowstate->isTimeout(); },
                FSMStringMap.right.at("Passive")
            )
        );
    }

    void pre_run()
    {
        lowstate->update();
        if(keyboard) keyboard->update();
    }

    void post_run()
    {
        lowcmd->unlockAndPublish();
    }

    static std::unique_ptr<LowCmd_t> lowcmd;
    static std::shared_ptr<LowState_t> lowstate;
    static std::shared_ptr<Keyboard> keyboard;

private:
    // キーボード条件をチェックする静的関数
    static bool checkKeyboardCondition(const std::string& condition) {
        if (!keyboard) return false;
        
        // "key.on_pressed" 形式の解析
        size_t dot_pos = condition.find(".on_pressed");
        if (dot_pos != std::string::npos) {
            std::string key_name = condition.substr(0, dot_pos);
            std::string current_key = keyboard->key();
            
            // デバッグ情報
            if (!current_key.empty()) {
                // spdlog::debug("Keyboard: '{}', checking: '{}'", current_key, condition);
            }
            
            // 矢印キー判定（PCキーボード）
            if ((key_name == "up" && current_key == "up" && keyboard->on_pressed) ||
                (key_name == "down" && current_key == "down" && keyboard->on_pressed) ||
                (key_name == "left" && current_key == "left" && keyboard->on_pressed) ||
                (key_name == "right" && current_key == "right" && keyboard->on_pressed)) {
                // spdlog::info("Arrow key transition: {} -> {}", current_key, condition);
                return true;
            }
            
            // 文字キー判定（a, b, x, y など）
            if (current_key == key_name && keyboard->on_pressed) {
                // spdlog::info("Keyboard transition: {} -> {}", current_key, condition);
                return true;
            }
        }
        
        return false;
    }
};