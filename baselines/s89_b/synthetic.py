"""Original fictional training situations. Every variation stays in train."""


def examples():
    names = '小晨 阿岚 老蔡 姐姐 小路 阿满 小邱 奶奶 老褚 小夕'.split()
    things = '窗帘 红背心 毛毯 那件外套 白衬衫 浴巾 棉被 丝巾 抹布 枕套'.split()
    objects = '一把锁 鼠标 球拍 蓝牙音箱 铁盒 那台风扇 遥控器 台灯 键盘 画板'.split()
    feelings = '开心 紧张 焦虑 兴奋 难过 失眠 生气 疲惫 头疼 委屈'.split()
    times = '今天 昨晚 早上 昨天 周一 傍晚 中午 前天 下午 今早'.split()
    verbs = '擦 挪动 甩卖 拆开 退掉 调换 转卖 拾掇 组装 擦拭'.split()
    for index, name in enumerate(names):
        other = names[index - 1]
        cloth, obj = things[index], objects[index]
        feeling, time, verb = feelings[index], times[index], verbs[index]
        pronoun = '他' if index % 2 == 0 else '她'
        yield (f'laundry chat A:{name}买了{cloth}。 B:{pronoun}{time}把它洗了。'
               f' | 0:买 {name} {cloth} | 洗 0:{name} 0:{cloth} t={time}')
        yield (f'workbench chat A:{obj}是{name}带来的。 A:后来又{verb}了。'
               f' | 0:带来 {name} {obj} | {verb} 0:{name} 0:{obj}')
        yield (f'ironing chat A:{name}收了{cloth}。 B:嗯。 A:熨好了。'
               f' | 0:收 {name} {cloth} | 熨 0:{name} 0:{cloth} r=好')
        yield (f'purchase chat A:说个事。 B:{time}{name}买了{obj}，然后又{verb}了。'
               f' | 买 {name} {obj} t={time} | {verb} {name} {obj}')
        yield (f'lending chat A:{name}借走了{obj}。 B:{pronoun}还没归还。'
               f' | 0:借走 {name} {obj} | 归还 0:{name} 0:{obj} f=n')
        yield (f'rumor chat B:真的？ A:听说{name}{time}没{verb}{obj}。'
               f' | {verb} {name} {obj} t={time} f=nq')
        yield (f'distress chat A:怎么啦？ B:{name}说：“我有点{feeling}。”'
               f' | {feeling} - - e={name} f=q')
        yield (f'confide chat A:{name}最近很忙。 A:{pronoun}{time}特别{feeling}。'
               f' | 0:忙 - - e={name} | {feeling} - - e=0:{name} t={time}')
        yield (f'empathy chat A:我{time}很{feeling}。 B:我也是。'
               f' | 0:{feeling} - - e=我 t={time} | 也是 - - e=我 i={feeling}')
        yield (f'condition chat A:{name}找到了{obj}。 B:假如{pronoun}又弄丢了呢？'
               f' | 0:找到 {name} {obj} | 弄丢 0:{name} 0:{obj} f=h')
        yield (f'forecast chat A:嗯？ A:如果{name}明天迟到，我就生气。'
               f' | 迟到 {name} - t=明天 f=h | 生气 - - e=我 f=h')
        yield (f'dispute chat A:{name}拿走了{cloth}。 B:不是{name}，是{other}拿走的。'
               f' | 0:拿走 {name} {cloth} | 拿走 {other} 0:{cloth}')
        yield (f'hesitation chat A:{name}和{other}？ B:他可能会辞职。'
               f' | 辞职 - - f=p')
        yield (f'chores task A:这是{cloth}。 B:请你把{cloth}晾干。'
               f' | 晾 你 {cloth} r=干 f=u')
        yield (f'remind task A:{name}修了{obj}。 B:麻烦你明天检查一下。'
               f' | 0:修 {name} {obj} | 检查 你 0:{obj} t=明天 f=u')
        yield (f'fault qa A:那个{obj}呢？ B:{obj}坏了吗？'
               f' | 坏 - {obj} f=u')
        yield (f'switch chat A:{name}带了{cloth}。 B:换个话题，我{time}跑步了。'
               f' | 0:带 {name} {cloth} | 跑步 我 - t={time}')
        yield (f'passive chat A:哎呀，{name}啊。 B:{obj}被{other}弄坏了。'
               f' | 弄坏 {other} {obj}')
        yield (f'clarify qa A:{name}{time}来了吗？ B:没来。'
               f' | 0:来 {name} - t={time} f=u | 来 0:{name} - f=n')
        yield (f'changeowner chat A:{name}捡到{obj}。 A:{other}也买了{cloth}。 B:{pronoun}刚才洗了。'
               f' | 0:捡到 {name} {obj} | 1:买 {other} {cloth} | 洗 1:{other} 1:{cloth}')
        yield (f'view chat A:{name}做了{obj}。 B:我没看见。'
               f' | 0:做 {name} {obj} | 看见 我 - f=n')
        yield (f'concern chat A:{name}感冒了。 B:我很担心{pronoun}。'
               f' | 0:感冒 - - e={name} | 担心 - 0:{name} e=我')
        yield (f'items chat A:你好{name}。 A:我带了{cloth}，还带了{obj}。'
               f' | 带#1 我 {cloth} | 带#2 我 {obj}')
        yield (f'buying qa A:谁买了{obj}？ B:{name}{time}买的。'
               f' | 0:买 - {obj} f=u | 买 {name} 0:{obj} t={time}')
        yield f'ack chat A:{name}的{cloth}？ B:嗯嗯。'
        yield f'calendar chat A:{time}？ B:就{time}吧。'
