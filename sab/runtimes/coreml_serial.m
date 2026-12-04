// A steady stream of batch-one requests gives the ANE the same load pattern each run.
#import <CoreML/CoreML.h>
#import <ImageIO/ImageIO.h>
#import <Foundation/Foundation.h>
#include <time.h>

static MLFeatureValue *feature(NSDictionary *spec, NSError **error) {
    if (spec[@"png"]) {
        CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)spec[@"png"], NULL);
        if (!source) return nil;
        CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
        CFRelease(source);
        if (!image) return nil;
        MLFeatureValue *value = [MLFeatureValue featureValueWithCGImage:image pixelsWide:CGImageGetWidth(image)
            pixelsHigh:CGImageGetHeight(image) pixelFormatType:kCVPixelFormatType_32BGRA options:nil error:error];
        CGImageRelease(image);
        return value;
    }
    NSData *data = spec[@"data"];
    NSString *type = spec[@"dtype"];
    NSDictionary *types = @{@"float32": @(MLMultiArrayDataTypeFloat32), @"float64": @(MLMultiArrayDataTypeDouble),
                            @"int32": @(MLMultiArrayDataTypeInt32)};
    NSNumber *number = types[type];
    if (!number) return nil;
    MLMultiArray *array = [[MLMultiArray alloc] initWithShape:spec[@"shape"] dataType:number.integerValue error:error];
    if (!array || data.length != array.count * ([type isEqual:@"float64"] ? 8 : 4)) return nil;
    memcpy(array.dataPointer, data.bytes, data.length);
    return [MLFeatureValue featureValueWithMultiArray:array];
}

static BOOL benchmark(NSString *path, NSDictionary *inputs, NSInteger warmups, NSInteger count,
                      double *ms, NSError **error) {
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    MLModel *model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:config error:error];
    if (!model) return NO;
    NSMutableDictionary *values = [NSMutableDictionary dictionary];
    for (NSString *name in inputs) {
        MLFeatureValue *value = feature(inputs[name], error);
        if (!value) {
            if (!*error) *error = [NSError errorWithDomain:@"SAB" code:1 userInfo:@{
                NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Could not prepare input %@", name]}];
            return NO;
        }
        values[name] = value;
    }
    MLDictionaryFeatureProvider *feed = [[MLDictionaryFeatureProvider alloc] initWithDictionary:values error:error];
    if (!feed) return NO;
    // Warm up and measure in one uninterrupted loop. Re-entering Python here
    // would give the ANE time to change power between requests.
    NSError *predictionError = nil;
    NSInteger i = -warmups;
    for (; i < count; ++i) @autoreleasepool {
        uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        id output = [model predictionFromFeatures:feed error:&predictionError];
        uint64_t elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
        if (!output) break;
        if (i >= 0) ms[i] = elapsed / 1e6;
    }
    *error = predictionError;
    return i == count;
}

// ctypes invokes this on the benchmark thread and releases the Python GIL.
int sab_measure_serial(const char *path, const void *bytes, size_t length, int warmups, int count,
                       double *ms, char *message, size_t capacity) {
    @autoreleasepool {
        NSError *error = nil;
        NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:length freeWhenDone:NO];
        NSDictionary *inputs = [NSPropertyListSerialization propertyListWithData:data options:NSPropertyListImmutable
                                                                          format:NULL error:&error];
        if (inputs && benchmark([NSString stringWithUTF8String:path], inputs, warmups, count, ms, &error)) return 0;
        snprintf(message, capacity, "%s", error.localizedDescription.UTF8String ?: "Invalid Core ML input");
        return 1;
    }
}
