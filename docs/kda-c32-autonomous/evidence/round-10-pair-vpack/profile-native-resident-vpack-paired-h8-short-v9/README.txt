Timeline file description:
1.msprof.json:Timeline report.
	CPU Layer: Data at the application layer, including the time consumption information of upper-layer application operators. This data is collected using msproftx or in other framework-based environments.
	CANN Layer: Data at the CANN layer, including the time consumption data of components (such as AscendCL and Runtime) and nodes (operators).
	Ascend Hardware Layer: Bottom-layer NPU data, including the time consumption data and iteration trace data of each task stream under Ascend Hardware, Communication data, Overlap Analysis data, and other system data.
	Overlap Analysis Layer: In cluster or multi-device scenarios, computation and communication are sometimes parallel. You can check the pipeline overlapping time (time when computation and communication are parallel) to evaluate computation and communication efficiency.
		Communication Layer: Communication time.
		Communication(Not Overlapped) Layer: Communication time that is not overlapped.
		Computing: Computation time.
		Free: Idle duration.

Summary file description:
1.op_statistic.csv:Call counts and execution time by operator type and core type.
	OP Type: Operator type.
	Core Type: Core type, such as AI_CORE, AI_VECTOR_CORE, or AI_CPU.
	Count: Number of calls.
	Total Time(us): Total call duration (μs).
	Avg Time(us), Min Time(us), Max Time(us): Average, minimum, and maximum call duration (μs).
	Ratio(%): Share of the total execution time in the corresponding device or model.
2.op_summary.csv:Operator details and execution time for AI Core, AI Vector Core, AI CPU, and communication operators.
	Op Name: Operator name.
	OP Type: Operator type. 
	Task Type: Task type. 
	Task Start Time: Task start time (μs).
	Task Duration: Task duration (μs), including the time spent scheduling the task to the accelerator, the execution time on the accelerator, and the completion response time.
	Task Wait Time: Time between the preceding task's end and the current task's start (μs). Zero if there is no preceding task or if the tasks overlap.
	Block Num: Number of running task blocks, which corresponds to the number of cores during task running.
	Mix Block Num: Number of running task blocks in Mix scenarios, which corresponds to the number of cores during task running.
	Context ID: Context ID.
	aiv_time: Theoretical task execution time on AI Vector Core (μs), calculated from cycle counts and mix block num. It assumes that all blocks start together and run for the same time.
	aicore_time: Theoretical task execution time on AI Core (μs), calculated from cycle counts and block num under the same assumption. The data is inaccurate in the manual frequency modulation, dynamic frequency modulation (the power consumption exceeds the default value), and Atlas 300V/Atlas 300I Pro scenarios. You are not advised referring to it.
	total_cycles: Number of cycles taken to execute all task instructions.
	Register value: Value of the custom register whose data is to be collected.
3.task_time.csv:Task timing summary.
	task_time(us): Task duration (μs), including scheduling, execution, and completion response.
	task_start(us): Task start time (μs).
	task_stop(us): Task end time (μs).
4.api_statistic.csv:CANN API execution time and call counts, grouped by level and API name.
	Level: Level of an API, including AscendCL, Runtime, Node, Model, and Communication.
	Time(us): Total call duration (μs).
	Count: Number of calls.
	Avg(us), Min(us), Max(us): Average, minimum, and maximum call duration (μs).
	Variance: Variance of call duration (μs²).

